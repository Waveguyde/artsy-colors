Artsy-colors is a small project by Waveguyde that aims to create Python colormaps from jpg files. 
The basic dataset is the cloud of image pixels in the RGB-space.
Currently two different concepts are implemented.
1. The algorithm performs a principle component analysis (PCA) in order to determine the direction in the RGB space where the variance maximizes.
   The color data is transformed into the new PCA coordinate system.
   Walking along the first PCA and computing the median of color values in the PC1 and PC2 dimensions captures most of the color variation.
   In a last step, a polynomial fit along the 3-D color curve ensures a smoothly varying colormap.
2. To identify discrete color values the function performs a simple k-means clustering in the 3-D RGB space.
