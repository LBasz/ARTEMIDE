import os
import sys
import ast
import numpy as np
import pandas as pd
from tqdm import tqdm

from astropy.io import fits
from astropy.wcs import WCS
from astropy.visualization import make_lupton_rgb, AsinhStretch, ImageNormalize

from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
from skimage.morphology import closing, square

################################################################################
################################################################################

def remove_small_objects(root, csv_file, area_min, delta, type, save_csv=True):
    """Remove from the csv file with ALL the simulated clusters the images that
    do not contain any lensed object with area larger at least than `area_min`.
    Save the csv file into a new one called: 
        'data-combined-no-small-'+str(area_min)+'.csv'
    """
    df_clusters  = pd.read_csv(root+csv_file)
    df_clusters_ = pd.DataFrame(columns=df_clusters.columns)
    fits_img     = list(df_clusters['FITS'].values)
    clusters     = list(set(list(df_clusters['cluster'].values)))

    for idx in tqdm(range(len(df_clusters))):
        cluster = None
        # get the name of the cluster of the current image
        for clst in clusters:
            if clst in fits_img[idx]:
                cluster = clst
                break
        dir_fits = root+cluster
        img_path = dir_fits+'/'+fits_img[idx]
        hdul     = fits.open(img_path)
        # fits header, WCS, pixelscale
        header     = hdul[0].header
        wcs        = WCS(hdul[1].header)
        pixelscale = np.abs(hdul[1].header['PC2_2'])
        # mask (image of the lensed source)
        if type=='KiDS':
            mask_g = hdul[4].data
            mask_r = hdul[5].data
            mask_i = hdul[6].data
            mask   = mask_g+mask_r+mask_i
        elif type=='EUCLID':
            mask_I = hdul[5].data
            mask_Y = hdul[6].data
            mask_J = hdul[7].data
            mask_H = hdul[8].data
            mask   = mask_I+mask_Y+mask_J+mask_H 
        hdul.close()
        masks_10_split, bboxes, areas, num_objs = get_mask_bboxes(mask=mask, area_min=area_min, delta=delta) 
        # If there is at least one object with area larger than `area_min`, append the row:
        if len(bboxes):
            df_clusters_.loc[len(df_clusters_)] = df_clusters.iloc[idx]
    if save_csv:
        df_clusters_.to_csv('data-combined-no-small-'+str(area_min)+'-'+str(delta)+'.csv', index=False)
    print('DONE!')

    return df_clusters_

################################################################################
################################################################################

def get_mask_bboxes(mask, threshf=0.05, area_min=0, delta=40):
    """
    Given the input a single array (999,999) containing only the simulated
    lensed images, this method puts a threshold given by 'threshf*np.max(mask)',
    which is exactly the same method we use in the simulation code to extract
    the bounding boxes. Then, the objects that remain are assigned a different
    label in the mask: 0 for the background, 1 for the first lensed image, 2
    for the second lensed image, and so on. Then we produce an array of
    binary masks, one for each single lensed image, obtaining and array of
    shape: (lensed_images+1,999,999), where +1 is because of the background
    class. We then neglect the 0th channel, which contains the mask of
    the background. Finally, for each binary mask, we get the bbox surrounding
    it, and compute its area.
    """
    thresh      = threshf*np.max(mask)
    bw          = closing(mask>thresh, square(3))
    cleared     = clear_border(bw)
    label_image = label(cleared)
    obj_ids     = np.unique(label_image)
    obj_ids     = obj_ids[1:] # neglect the 0th channel, which is a mask of the background
    num_objs    = len(obj_ids)
    #print('label_image.shape =',label_image.shape)
    masks_10    = label_image == obj_ids[:, None, None]
    masks_10    = masks_10.astype('uint8')
    #print('masks_10.shape =', masks_10.shape)
    boxes = []
    areas = []
    for region in regionprops(label_image):
        minr, minc, maxr, maxc = region.bbox
        xmin = minc
        xmax = maxc
        ymin = minr
        ymax = maxr
        dx   = xmax - xmin
        dy   = ymax - ymin
        cond_1 = (region.area >= area_min-0.10*area_min) 
        cond_2 = (dx >= delta)
        cond_3 = (dy >= delta)
        # print('\n')
        # print(region.area)
        # print(dx)
        # print(dy)
        # If the bbox is sufficiently large, append it
        if (cond_1 and (cond_2 or cond_3)):
            boxes.append([xmin, ymin, xmax, ymax])
            areas.append(region.area)
    #print('boxes =', boxes)
    return masks_10, boxes, areas, num_objs

################################################################################
################################################################################

def list_csv_files(directory):
    try:
        # Ensure the provided directory exists
        if not os.path.exists(directory):
            raise FileNotFoundError(f"The directory '{directory}' does not exist.")
        # Initialize an empty list to store CSV files
        csv_files = []
        # List all files in the directory
        files = os.listdir(directory)
        # Filter files that end with ".csv"
        csv_files = [file for file in files if file.endswith(".csv")]
        # Print the list of CSV files
        #if csv_files:
        #    print(f"CSV files in '{directory}':")
        #    for csv_file in csv_files:
        #        print(csv_file)
        #else:
        #    print(f"No CSV files found in '{directory}'.")
        return csv_files

    except Exception as e:
        print(f"An error occurred: {str(e)}")

################################################################################
################################################################################

def clip_percentile(img, perc=98):
    """
    Clips the pixel values of an image based on the given percentile.

    Parameters:
    img (numpy.ndarray): The input image.
    perc (float): The percentile value to clip the pixel values. Default is 98.

    Returns:
    numpy.ndarray: The clipped image.

    Raises:
    AssertionError: If the percentile value is not between 0 and 100.
    """
    assert perc<100
    assert perc>0
    if len(np.shape(img))==2:
        img = np.expand_dims(img, axis=0)
    lim = 100-perc
    img_clipped = np.zeros_like(img)
    for i in range(img.shape[0]):
        img_i   = img[i,:,:]
        img_i_f = img_i.flatten()
        p1      = np.percentile(img_i_f, 100-(perc+lim/2.))
        p2      = np.percentile(img_i_f,     (perc+lim/2.))
        clipped = np.clip(img_i, p1, p2)
        img_clipped[i,:,:] = clipped
    if np.shape(img_clipped)[0]==1:
        img_clipped = np.squeeze(img_clipped)
    return img_clipped

################################################################################
################################################################################

def max_min_image(root, clusters, type, clip=True, clip_perc=98):
    min_cl  = []
    max_cl  = []
    mean_cl = []
    std_cl  = []
    for cluster in tqdm(clusters):
        # if cluster!='A2744':
        #     continue
        dir_fits   = root+cluster
        dir_csv    = root+'csv/'
        df_cluster = pd.read_csv(dir_csv+'data-'+cluster+'.csv')
        fits_img   = sorted(list(df_cluster['FITS'].values))
        min_im  = []
        max_im  = []
        mean_im = []
        std_im  = []
        for fits_file in fits_img:
            # load fits image
            img_path = dir_fits+'/'+fits_file
            hdul     = fits.open(img_path)
            # images
            if type=='KiDS':
                img_g = hdul[1].data
                img_r = hdul[2].data
                img_i = hdul[3].data
                img   = np.stack((img_i, img_r, img_g))
            elif type=='EUCLID':
                img_I  = hdul[1].data
                img_Y  = hdul[2].data
                img_JH = (hdul[3].data + hdul[4].data)/2.
                img    = np.stack((img_I, img_Y, img_JH))
            hdul.close()
            # Remove the nan with the average value of the image, but computed 
            # without considering the nan values
            for i, band in enumerate(img):
                #print('NaN in: ', fits_file)
                if np.isnan(band).any():
                    img[i] = np.nan_to_num(band, nan=np.nanmean(band))
            # if np.isnan(img).any():
            #     print('NaN in: ', fits_file)
            #     if np.isnan(img[0]).any():
            #         print('NaN in I/g')
            #     if np.isnan(img[1]).any():  
            #         print('NaN in Y/r')
            #     if np.isnan(img[2]).any():
            #         print('NaN in JH/i')
            if clip:
                old_shape = np.shape(img)
                img = clip_percentile(img, perc=clip_perc)
                assert np.shape(img)==old_shape
            #    
            min_im.append(np.min(img))
            max_im.append(np.max(img))
            mean_im.append(np.mean(img))
            std_im.append(np.std(img))

        min_cl.append(np.min(min_im))
        max_cl.append(np.max(max_im))
        mean_cl.append(np.mean(mean_im))
        std_cl.append(np.mean(std_im))

    return min_cl, max_cl, mean_cl, std_cl

################################################################################
################################################################################

def stretch_ds9_asinh(img, clip_percent=99.5, asinh_a=0.1):
    """
    Stretches astronomical image data using an ASINH stretch with percentile clipping,
    similar to SAOImage DS9.

    Parameters:
    ----------
    img : numpy.ndarray
        The 2D array containing the image data.
    clip_percent : float, optional
        The percentage of the data to retain for scaling.
        For example, 99.5 means the scaling will be done between the
        (100-99.5)/2 and 100 - (100-99.5)/2 percentiles. Default is 99.5.
    asinh_a : float, optional
        The 'a' parameter for the AsinhStretch, which controls the transition
        point from linear to logarithmic behavior. Smaller 'a' values give
        a more logarithmic stretch, enhancing fainter features more.
        Default is 0.1.

    Returns:
    -------
    numpy.ndarray
        The stretched image data, typically in the range [0, 1].
    """
    if not isinstance(img, np.ndarray):
        raise TypeError("Input img must be a NumPy array.")
    if img.ndim != 2:
        raise ValueError("Input img must be a 2D array.")

    # Calculate the percentile levels for clipping
    lower_percentile = (100.0 - clip_percent) / 2.0
    upper_percentile = 100.0 - lower_percentile

    # Determine the intensity values at these percentiles
    # Using nanpercentile to be robust to potential NaN values in FITS data
    vmin, vmax = np.nanpercentile(img, [lower_percentile, upper_percentile])

    if np.isnan(vmin) or np.isnan(vmax):
        # If all values are NaN, raise an error
        raise ValueError("All values in the image data are NaN.")

    if vmin == vmax: # If all values are the same after percentile calculation (e.g. highly sparse data or small image)
        # Avoid division by zero in normalization.
        raise ValueError("vmin and vmax are equal. Cannot stretch image.")

    # Create the ASINH stretch object
    stretch = AsinhStretch(a=asinh_a)

    # Create the ImageNormalize object that will handle clipping, normalization, and stretching
    # clip=True ensures that values outside [vmin, vmax] are clipped to vmin or vmax
    # before normalization and stretching.
    norm = ImageNormalize(vmin=vmin, vmax=vmax, stretch=stretch, clip=True)

    # Apply the normalization and stretch
    stretched_img = norm(img)

    return stretched_img

################################################################################
################################################################################

def max_min_image_channel_asinh(root, clusters, type, clip_percent=99.5, asinh_a=0.1):
    # ch0 = g/I, ch1 = r/Y, ch2 = i/JH
    if type=='KiDS':
        ch0 = 'g'
        ch1 = 'r'
        ch2 = 'i'
    elif type=='EUCLID':
        ch0 = 'I'
        ch1 = 'Y'
        ch2 = 'JH'
    min_cl  = {ch0: [], ch1: [], ch2: []}
    max_cl  = {ch0: [], ch1: [], ch2: []}
    mean_cl = {ch0: [], ch1: [], ch2: []}
    std_cl  = {ch0: [], ch1: [], ch2: []}
    #
    for cluster in tqdm(clusters):
        #if cluster!='A2744':
        #    continue
        dir_fits   = root+cluster
        dir_csv    = root+'csv/'
        df_cluster = pd.read_csv(dir_csv+'data-'+cluster+'.csv')
        fits_img   = sorted(list(df_cluster['FITS'].values))
        min_im  = {ch0: [], ch1: [], ch2: []}
        max_im  = {ch0: [], ch1: [], ch2: []}
        mean_im = {ch0: [], ch1: [], ch2: []}
        std_im  = {ch0: [], ch1: [], ch2: []}
        for fits_file in fits_img:
            # load fits image
            img_path = dir_fits+'/'+fits_file
            hdul     = fits.open(img_path)
            # images
            if type=='KiDS':
                img_g = hdul[1].data
                img_r = hdul[2].data
                img_i = hdul[3].data
                img   = np.stack((img_i, img_r, img_g))
            elif type=='EUCLID':
                img_I  = hdul[1].data
                img_Y  = hdul[2].data
                img_JH = (hdul[3].data + hdul[4].data)/2.
                img    = np.stack((img_I, img_Y, img_JH))
            hdul.close()
            # Remove the nan with the average value of the image, but computed 
            # without considering the nan values
            for i, band in enumerate(img):
                #print('NaN in: ', fits_file)
                if np.isnan(band).any():
                    img[i] = np.nan_to_num(band, nan=np.nanmean(band))
            old_shape = np.shape(img) # (3, 1199, 1199)
            img[0] = stretch_ds9_asinh(img[0], clip_percent=clip_percent, asinh_a=asinh_a)
            img[1] = stretch_ds9_asinh(img[1], clip_percent=clip_percent, asinh_a=asinh_a)
            img[2] = stretch_ds9_asinh(img[2], clip_percent=clip_percent, asinh_a=asinh_a)
            assert np.shape(img)==old_shape
            #print(np.shape(img)) # (3, 1199, 1199)
            for i, key in enumerate(min_im):
                min_im[key].append(np.min(img[i]))
                max_im[key].append(np.max(img[i]))
                mean_im[key].append(np.mean(img[i]))
                std_im[key].append(np.std(img[i]))
            #break
    
        for key in min_cl:
            min_cl[key].append(np.min(min_im[key]))
            max_cl[key].append(np.max(max_im[key]))
            mean_cl[key].append(np.mean(mean_im[key]))
            std_cl[key].append(np.mean(std_im[key]))

    return min_cl, max_cl, mean_cl, std_cl

################################################################################
################################################################################

def max_min_image_channel(root, clusters, type, clip=True, clip_perc=98, lupton=False):
    # ch0 = g/I, ch1 = r/Y, ch2 = i/JH
    if type=='KiDS':
        ch0 = 'g'
        ch1 = 'r'
        ch2 = 'i'
    elif type=='EUCLID':
        ch0 = 'I'
        ch1 = 'Y'
        ch2 = 'JH'
    min_cl  = {ch0: [], ch1: [], ch2: []}
    max_cl  = {ch0: [], ch1: [], ch2: []}
    mean_cl = {ch0: [], ch1: [], ch2: []}
    std_cl  = {ch0: [], ch1: [], ch2: []}
    #
    for cluster in tqdm(clusters):
        #if cluster!='A2744':
        #    continue
        dir_fits   = root+cluster
        dir_csv    = root+'csv/'
        df_cluster = pd.read_csv(dir_csv+'data-'+cluster+'.csv')
        fits_img   = sorted(list(df_cluster['FITS'].values))
        min_im  = {ch0: [], ch1: [], ch2: []}
        max_im  = {ch0: [], ch1: [], ch2: []}
        mean_im = {ch0: [], ch1: [], ch2: []}
        std_im  = {ch0: [], ch1: [], ch2: []}
        for fits_file in fits_img:
            # load fits image
            img_path = dir_fits+'/'+fits_file
            hdul     = fits.open(img_path)
            # images
            if type=='KiDS':
                img_g = hdul[1].data
                img_r = hdul[2].data
                img_i = hdul[3].data
                img   = np.stack((img_i, img_r, img_g))
            elif type=='EUCLID':
                img_I  = hdul[1].data
                img_Y  = hdul[2].data
                img_JH = (hdul[3].data + hdul[4].data)/2.
                img    = np.stack((img_I, img_Y, img_JH))
            hdul.close()
            # Remove the nan with the average value of the image, but computed 
            # without considering the nan values
            for i, band in enumerate(img):
                #print('NaN in: ', fits_file)
                if np.isnan(band).any():
                    img[i] = np.nan_to_num(band, nan=np.nanmean(band))
            # if np.isnan(img).any():
            #     print('NaN in: ', fits_file)
            #     if np.isnan(img[0]).any():
            #         print('NaN in I/g')
            #     if np.isnan(img[1]).any():  
            #         print('NaN in Y/r')
            #     if np.isnan(img[2]).any():
            #         print('NaN in JH/i')
            if clip != 0:
                old_shape = np.shape(img)
                img = clip_percentile(img, perc=clip_perc)
                assert np.shape(img)==old_shape
                #print(np.shape(img)) # (3, 1199, 1199)
            if lupton:
                img = make_lupton_rgb(img[0], img[1], img[2], 
                                      stretch=0.5, 
                                      Q=10,
                                      minimum=0)
                img = np.moveaxis(img, -1, 0)
                # make_lupton_rgb() returns images in uint8 in [0,255]
                img = img / 255.
                #print(np.shape(img)) # (3, 1199, 1199)
            #    
            for i, key in enumerate(min_im):
                min_im[key].append(np.min(img[i]))
                max_im[key].append(np.max(img[i]))
                mean_im[key].append(np.mean(img[i]))
                std_im[key].append(np.std(img[i]))
            
            #break
    
        for key in min_cl:
            min_cl[key].append(np.min(min_im[key]))
            max_cl[key].append(np.max(max_im[key]))
            mean_cl[key].append(np.mean(mean_im[key]))
            std_cl[key].append(np.mean(std_im[key]))

    return min_cl, max_cl, mean_cl, std_cl

################################################################################
################################################################################