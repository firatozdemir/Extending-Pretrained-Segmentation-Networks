# Script taken from https://github.com/baumgach/acdc_segmenter; we made minor adaptions to fit our method
#
# Authors:
# Christian F. Baumgartner (c.f.baumgartner@gmail.com)
# Lisa M. Koch (lisa.margret.koch@gmail.com)

import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

try:
    import cv2
except:
    logging.warning('Could not import opencv. Augmentation functions will be unavailable.')
else:

    def augmentation_function(images, labels, **kwargs):
        '''
        Function taken from ACDC Segmenter: https://github.com/baumgach/acdc_segmenter
        Function for augmentation of minibatches. It will transform a set of images and corresponding labels
        by a number of optional transformations. Each image/mask pair in the minibatch will be seperately transformed
        with random parameters.
        :param images: A numpy array of shape [minibatch, X, Y, (Z), nchannels]
        :param labels: A numpy array containing a corresponding label mask
        :param do_rotations: Rotate the input images by a random angle between -15 and 15 degrees.
        :param do_scaleaug: Do scale augmentation by sampling one length of a square, then cropping and upsampling the image
                            back to the original size.
        :param do_fliplr: Perform random flips with a 50% chance in the left right direction.
        :return: A mini batch of the same size but with transformed images and masks.
        '''

        if images.ndim > 4:
            raise AssertionError('Augmentation will only work with 2D images')

        do_rotations = kwargs.get('do_rotations', False)
        do_scaleaug = kwargs.get('do_scaleaug', False)
        do_fliplr = kwargs.get('do_fliplr', False)
        is_row_column_flipped = kwargs.get('is_row_column_flipped', False)

        prng = kwargs.get('prng', np.random.RandomState())


        new_images = []
        new_labels = []
        num_images = images.shape[0]

        for ii in range(num_images):

            img = np.squeeze(images[ii,...])
            lbl = np.squeeze(labels[ii,...])

            # ROTATE
            if do_rotations:
                angles = kwargs.get('angles', (-15,15))
                random_angle = prng.uniform(angles[0], angles[1])
                img = rotate_image(img, random_angle)
                lbl = rotate_image(lbl, random_angle, interp=cv2.INTER_NEAREST)

            # RANDOM CROP SCALE
            if do_scaleaug:
                offset = kwargs.get('offset', 30)
                n_x, n_y = img.shape
                r_y = prng.random_integers(n_y-offset, n_y)
                p_x = prng.random_integers(0, n_x-r_y)
                p_y = prng.random_integers(0, n_y-r_y)

                img = resize_image(img[p_y:(p_y+r_y), p_x:(p_x+r_y)],(n_x, n_y))
                lbl = resize_image(lbl[p_y:(p_y + r_y), p_x:(p_x + r_y)], (n_x, n_y), interp=cv2.INTER_NEAREST)

            # RANDOM FLIP
            if do_fliplr:
                coin_flip = prng.randint(2)
                if coin_flip == 0:
                    if is_row_column_flipped:
                        img = np.flipud(img)
                        lbl = np.flipud(lbl)
                    else:
                        img = np.fliplr(img)
                        lbl = np.fliplr(lbl)


            new_images.append(img[..., np.newaxis])
            new_labels.append(lbl[...])

        sampled_image_batch = np.asarray(new_images)
        sampled_label_batch = np.asarray(new_labels)

        return sampled_image_batch, sampled_label_batch


    def rotate_image(img, angle, interp=cv2.INTER_LINEAR):

        rows, cols = img.shape[:2]
        rotation_matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
        return cv2.warpAffine(img, rotation_matrix, (cols, rows), flags=interp)


    def resize_image(im, size, interp=cv2.INTER_LINEAR):

        im_resized = cv2.resize(im, (size[1], size[0]), interpolation=interp)  # swap sizes to account for weird OCV API
        return im_resized