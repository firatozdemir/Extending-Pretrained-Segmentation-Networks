# Copyright (C) Firat Ozdemir, ETH Zurich, 2018.
#Author: Firat Ozdemir, ETH Zurich, 2018, fozdemir@gmail.com

import numpy as np
import external


class SeedKeeper:
    """ Simple class to manage seeds for experimental repeatability."""
    def __init__(self, initial_seed=1991):
        self.seed = initial_seed
        self.prng = np.random.RandomState(initial_seed)
    def setSeed(self, seed):
        self.prng.seed(seed=seed)
    def fetch(self):
        return self.prng

def get_class_weights(gt, verbose=True, ignore_inds=[255]):
    '''
    Function returns the weight of each class inversely proportional to the number of label voxel count.
    Note that if a label does not exist in gt, it's ignored.
    :param gt: ground truth data with integer labels of each class.
    :return: class weights
    '''
    if isinstance(gt, list):
        un_items = []
        for item in range(len(gt)):
            un_items.append(np.unique(gt[item]))
        un_items = [subl for i in un_items for subl in i]
        unique_labels = np.sort(np.unique(un_items))
        for item in range(len(gt)):
            gt_curr = gt[item]
            count = np.asarray([np.sum(gt_curr == i) for i in unique_labels if i not in ignore_inds])
    else:
        unique_labels = np.sort(np.unique(gt))
        count = np.asarray([np.sum(gt == i) for i in unique_labels if i not in ignore_inds])
    class_weights = float(np.max(count)) / count.astype(np.float)
    class_weights /= np.sum(class_weights)

    if verbose:
        print('Unique labels are: '+str(unique_labels)+'\nClass weights are: '+str(class_weights))

    return class_weights


def generator_hdf5_samples(batch_size, images, masks, shuffle_samples=True, seed_keeper=None, **kwargs):
    preprocess = lambda x: x

    supplementary_images = kwargs.get('supplementary_images', None)
    num_input_channels = kwargs.get('num_input_channels', 1)
    modify_y_batch_fct = kwargs.get('modify_gt', lambda x: x)
    return_sample_inds = kwargs.get('return_sample_inds', False)
    augment_batch = kwargs.get('augment_batch', False)
    do_rotations = kwargs.get('do_rotations', False)
    do_scaleaug = kwargs.get('do_scaleaug', False)
    do_fliplr = kwargs.get('do_fliplr', False)
    is_row_column_flipped = kwargs.get('is_row_column_flipped', False)

    imshape = images.shape[1:3]

    random_indices = np.arange(images.shape[0])
    n_images = images.shape[0]

    if seed_keeper is None:
        seed_keeper = SeedKeeper(1991)
    if shuffle_samples:
        seed_keeper.prng.shuffle(random_indices)

    num_single_it = int(np.ceil(n_images / batch_size))
    num_total_iterations = kwargs.get("num_total_iterations", num_single_it)
    num_repetitions_of_dataset = int(np.ceil(num_total_iterations / num_single_it))

    it_count = 0
    for d_i in range(0, num_repetitions_of_dataset):
        if d_i != 0:
            if shuffle_samples:
                seed_keeper.prng.shuffle(random_indices)
        if d_i == num_repetitions_of_dataset - 1:
            range_max = batch_size * (num_total_iterations - ((num_repetitions_of_dataset - 1) * num_single_it))
        else:
            range_max = n_images
        # print('range_max: %d' % ( range_max))
        for b_i in range(0, range_max, batch_size):
            ind_b = b_i
            it_count += 1
            if b_i + batch_size > n_images:
                # print('Number of samples exceeded available images.')
                # Give the last bit again with a few repetitions
                ind_b = n_images - batch_size
                # continue

            # HDF5 requires indices to be in increasing order
            batch_indices = np.sort(random_indices[ind_b:ind_b + batch_size])

            x = images[batch_indices, ...]
            x = preprocess(x)
            x = np.reshape(x, newshape=[batch_size] + list(imshape) + [num_input_channels])

            if masks is None:
                y = None
            else:
                y = masks[batch_indices, ...]
                y = modify_y_batch_fct(y)
                y = np.reshape(y, newshape=[batch_size] + list(imshape))

            if supplementary_images is None:
                supp_im = None
            else:
                supp_im = supplementary_images[batch_indices, ...]
                supp_im = np.reshape(supp_im, newshape=[batch_size] + list(imshape) + [-1])

            if augment_batch:

                prng_state = seed_keeper.prng.get_state()  # to make sure every channel gets same augment
                x, y = external.image_utils.augmentation_function(x, y,
                                                         do_rotations=do_rotations,
                                                         do_scaleaug=do_scaleaug,
                                                         do_fliplr=do_fliplr,
                                                         is_row_column_flipped=is_row_column_flipped,
                                                         prng=seed_keeper.prng)
                if supp_im is not None:
                    seed_keeper.prng.set_state(prng_state)
                    x_tmp, supp_im = external.image_utils.augmentation_function(x, supp_im,
                                                                       do_rotations=do_rotations,
                                                                       do_scaleaug=do_scaleaug,
                                                                       do_fliplr=do_fliplr,
                                                                       is_row_column_flipped=is_row_column_flipped,
                                                                       prng=seed_keeper.prng)

                else:
                    print('Augmentation requested, but "exp_config" not provided. Skipping..')

            if return_sample_inds:
                if supp_im is not None:
                    yield x, y, supp_im, batch_indices
                else:
                    yield x, y, batch_indices
            else:
                if supp_im is not None:
                    yield x, y, supp_im
                else:
                    yield x, y

