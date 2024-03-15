
def area(box):
	"""Computes area of boxes.
	B: batch_size
	N: number of boxes
	Args:
		box: a float Tensor with [N, 4], or [B, N, 4].
	Returns:
		a float Tensor with [N], or [B, N]
	"""
	with tf.name_scope('Area'):
		y_min, x_min, y_max, x_max = tf.split(value=box, 
							  				  num_or_size_splits=4, 
											  axis=-1)
		return tf.squeeze((y_max - y_min) * (x_max - x_min), axis=-1)


def intersection(gt_boxes, boxes):
	"""Compute pairwise intersection areas between boxes.
		B: batch_size
		N: number of groundtruth boxes.
		M: number of anchor boxes.
  	Args:
		gt_boxes: a float Tensor with [N, 4], or [B, N, 4]
		boxes: a float Tensor with [M, 4], or [B, M, 4]
	Returns:
		a float Tensor with shape [N, M] or [B, N, M] representing pairwise
		intersections.
  	"""
	with tf.name_scope('Intersection'):
		y_min1, x_min1, y_max1, x_max1 = tf.split(value=gt_boxes, 
												  num_or_size_splits=4, 
												  axis=-1)
		y_min2, x_min2, y_max2, x_max2 = tf.split(value=boxes, 
												  num_or_size_splits=4, 
												  axis=-1)

		boxes_rank = len(boxes.shape)
		perm = [1, 0] if boxes_rank == 2 else [0, 2, 1]
		# [N, M] or [B, N, M]
		y_min_max = tf.minimum(y_max1, tf.transpose(y_max2, perm))
		y_max_min = tf.maximum(y_min1, tf.transpose(y_min2, perm))
		x_min_max = tf.minimum(x_max1, tf.transpose(x_max2, perm))
		x_max_min = tf.maximum(x_min1, tf.transpose(x_min2, perm))

		intersect_heights = y_min_max - y_max_min
		intersect_widths  = x_min_max - x_max_min
		zeros_t           = tf.cast(0, intersect_heights.dtype)
		intersect_heights = tf.maximum(zeros_t, intersect_heights)
		intersect_widths  = tf.maximum(zeros_t, intersect_widths)
		return intersect_heights * intersect_widths


def iou_pairwise(gt_boxes, boxes):
	"""Computes pairwise intersection-over-union between box collections.
	Args:
		gt_boxes: a float Tensor with [N, 4].
		boxes: a float Tensor with [M, 4].
	Returns:
		a Tensor with shape [N, M] representing pairwise iou scores.
	"""
	with tf.name_scope('IOU'):
		intersections  = intersection(gt_boxes, boxes)
		gt_boxes_areas = area(gt_boxes)
		boxes_areas    = area(boxes)
		boxes_rank     = len(boxes_areas.shape)
		boxes_axis     = 1 if (boxes_rank == 2) else 0
		gt_boxes_areas = tf.expand_dims(gt_boxes_areas, -1)
		boxes_areas    = tf.expand_dims(boxes_areas, boxes_axis)
		unions = gt_boxes_areas + boxes_areas
		unions = unions - intersections
		return tf.where(
			tf.equal(intersections, 0.0), tf.zeros_like(intersections),
			tf.truediv(intersections, unions))


def compute_results(gt_boxes, gt_labels, bboxes, bprobs, coords, radec, iou_threshold=0.5, df_out=None):
	"""
	gt_boxes: ground thruth boxes (N, 4), i.e. (N, x1, y1, x2, y2)
	gt_labels: ground thruth labels (N,)
	bboxes: predicted bounding boxes (M, 4), i.e. (M, x1, y1, x2, y2)
	bprobs: predicted positive probability (M, )
	coords: physical coords
	radec: physical coords (center of the box)
	iou_threshold:
	df_out:
	"""

	gt_indices = np.arange(gt_boxes.shape[0], dtype=int)
	bb_indices = np.arange(bboxes.shape[0],   dtype=int)

	# output shape (N, M)
	iou = iou_pairwise(gt_boxes.astype(np.float32), bboxes.astype(np.float32))
	iou = iou.numpy()
	# for each gt_box the corresponding best bbox 
	best_bbox_4gtbox = np.argmax(iou, axis=1) # shape (N, )
	# selection of the best bbox based on iou (>iou_threshold)
	matched = np.where(iou[np.arange(iou.shape[0]), best_bbox_4gtbox]>=iou_threshold)

	# Thus, these are the gt_boxes and the corresponding best bounding boxes, 
	# they have the same shape
	gt_boxes_matched, bboxes_matched = gt_boxes[matched], bboxes[best_bbox_4gtbox[matched]]
	gt_indices_matched = gt_indices[matched]
	gt_labels_matched  = gt_labels[matched]
	bb_indices_matched = bb_indices[best_bbox_4gtbox[matched]]
	bprobs_matched = bprobs[best_bbox_4gtbox[matched]]
	coords_matched = coords[best_bbox_4gtbox[matched]]
	radec_matched  = radec[best_bbox_4gtbox[matched]]

	# gt_boxes not matched
	mask = np.ones(gt_boxes.shape[0], dtype=bool)
	mask[matched] = False
	gt_boxes_notmatched   = gt_boxes[mask]
	gt_indices_notmatched = gt_indices[mask]
	gt_labels_notmatched  = gt_labels[mask]

	# bboxes not matched, i.e. candidates "photometrically" selected
	mask = np.ones(bboxes.shape[0], dtype=bool)
	mask[best_bbox_4gtbox[matched]] = False
	bboxes_notmatched     = bboxes[mask]
	bb_indices_notmatched = bb_indices[mask]
	bprobs_notmatched     = bprobs[mask]
	coords_notmatched     = coords[mask]
	radec_notmatched      = radec[mask]

	# Let's put together, by adding a column "matched", a ternary value stating
	# if the raw isn't matched (0), is matched (1), candidates (2)
	header = ['GT_x1',  'GT_y1',   'GT_x2',  'GT_y2', 'LABEL', 'MATCHED', 
	       	  'BB_x1',  'BB_y1',   'BB_x2',  'BB_y2',
		      'BB_ra1', 'BB_dec1', 'BB_ra2', 'BB_dec2', 'PROB', 'PRED_RA', 'PRED_DEC']

	# 1 - matched, shape: (n, gt_bb(4), gt_lbl(1), match(1), bb(4), cord(4), prob(1), radec(2)) = (n, gt(4+1) + match(1) + pred(4+4+1+2)) = (n, 17)
	matched = np.concatenate([
		gt_boxes_matched, gt_labels_matched.reshape(-1,1), 
		np.ones((gt_boxes_matched.shape[0],1)),
		bboxes_matched, coords_matched, bprobs_matched.reshape(-1,1),
		radec_matched], axis=1)

	# 2 - gt not matched; (n, 15) = (n, gt_bb(4) + gt_lbl(1) + match(1) + ZEROS(11))
	gt_notmatched = np.concatenate([
		gt_boxes_notmatched, gt_labels_notmatched.reshape(-1,1), 
		np.zeros((gt_boxes_notmatched.shape[0],1)),
		-9999.99*np.ones((gt_boxes_notmatched.shape[0], 11))], axis=1)

	# 3 - bb not matched (i.e. candicates); (n, 17) = (n, ZEROS(5) + match(1) + bb(4) + cord(4) + prob(1) + radec(2) )
	bb_notmatched = np.concatenate([
		-9999.99*np.ones((bboxes_notmatched.shape[0], 5)),
		np.ones((bboxes_notmatched.shape[0], 1))*2,
		bboxes_notmatched, coords_notmatched, bprobs_notmatched.reshape(-1,1),
		radec_notmatched], axis=1)


    if not df_out is None:
        data_matched = df_out.values[gt_indices_matched]
        matched      = np.concatenate([data_matched, matched], axis=1)

        data_notmatched = df_out.values[gt_indices_notmatched]
        gt_notmatched   = np.concatenate([data_notmatched, gt_notmatched], axis=1)

        bb_notmatched = np.concatenate([-9999.99*np.ones((bb_notmatched.shape[0], df_out.values.shape[1])), bb_notmatched], axis=1)
        header = list(df_out.columns) + header


    out = np.concatenate([matched, gt_notmatched, bb_notmatched], axis=0)
    df  = pd.DataFrame(data=out, columns=header)
 
    matched = np.array(df['MATCHED'].astype(int))
    y_true  = np.array(df['LABEL'].astype(int))
    
    pos = np.where(y_true == 1)[0].shape[0]
    tps = np.where((y_true == 1) & (matched==1))[0].shape[0]
    fps = np.where((y_true == 0) & (matched==1))[0].shape[0]
    prd = np.where(matched==1)[0].shape[0]
    fns = np.where((y_true == 1) & (matched==0))[0].shape[0]
    fnd = np.where((matched==1)  | (matched==2))[0].shape[0]
    
    performances = {
        'pos' : pos,
        'fnd' : fnd,
        'prd' : prd,
        'tps' : tps,
        'fps' : fps,
        'fns' : fns}

	return df, performances