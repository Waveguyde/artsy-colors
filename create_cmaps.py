import numpy as np
from PIL import Image
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def jpg2cmap(image_path,levels,cmap=True,allow_discontinuities=None,discrete_colors=False):
    
    # Open the image
    img       = Image.open(image_path)
    
    # Convert the image to a numpy array
    img_array = np.array(img)

    # Filter for black and white\n",
    valid     = ((img_array[:, :, 0] > 0) & (img_array[:, :, 1] > 0) & (img_array[:, :, 2] > 0) &
                      (img_array[:, :, 0] < 255) & (img_array[:, :, 1] < 255) & (img_array[:, :, 2] < 255))
    
    rgb_data  = img_array[valid]

    if discrete_colors == False:
        # Perform PCA
        pca       = PCA(n_components=3)
        pca.fit(rgb_data)
        
        # Project the original data onto the new coordinate system
        transformed_data = np.dot(rgb_data, pca.components_.T)
        
        # Create an independent variable for the first PC
        PC_1 = np.linspace(np.min(transformed_data[:,0]),np.max(transformed_data[:,0]),levels)
        PC_2 = []
        PC_3 = []
            
        width=(np.max(transformed_data[:,0])-np.min(transformed_data[:,0]))/levels
            
        # Walk along first PC and compute medians for the second and third PC
        for step in range(len(PC_1)):
            mask = np.where((transformed_data[:,0] < PC_1[step]+width) & (transformed_data[:,0] > PC_1[step]-width))
            PC_2 = np.append(PC_2,np.nanmedian(transformed_data[mask,1]))
            PC_3 = np.append(PC_3,np.nanmedian(transformed_data[mask,2]))
                
        # if discontinuities are not allowed
        if allow_discontinuities is None:  
                
            # Do a polynomial fit to the second and third PC
            PC_2_fit = np.polyval(np.polyfit(PC_1,PC_2,8),PC_1)
            PC_3_fit = np.polyval(np.polyfit(PC_1,PC_3,8),PC_1)
            
            # Create the color vector and transform back to the RGB-space
            PC_color_vector = np.array([PC_1,PC_2_fit,PC_3_fit])
            color_vector    = np.dot(PC_color_vector.T, pca.components_)
                
        # if discontinuities are allowed
        else:  
                
            # Create the color vector and transform back to the RGB-space
            PC_color_vector = np.array([PC_1,PC_2,PC_3])
            color_vector    = np.dot(PC_color_vector.T, pca.components_)
        
            # Filter values smaller than 0 and larger than 255
        valid = np.where((color_vector[:,0]>=0) & (color_vector[:,1]>=0) & (color_vector[:,2]>=0) & 
                         (color_vector[:,0]<=255) & (color_vector[:,1]<=255) & (color_vector[:,2]<=255))
        norm  = np.squeeze(color_vector[valid,:])

    if discrete_colors == True:

        kmeans = KMeans(n_clusters=levels, random_state=0, n_init="auto").fit(rgb_data)
        color_rgb = kmeans.cluster_centers_
        brightness = []
        for i in range(color_rgb.shape[0]):
            brightness = np.append(brightness,np.sqrt(color_rgb[i,0]**2+color_rgb[i,1]**2+color_rgb[i,2]**2))

        s = np.argsort(brightness)
        norm = color_rgb[s,:]
    
    
    norm /= 255

    if cmap == True:
        return ListedColormap(norm)
    if cmap == False:
        return norm