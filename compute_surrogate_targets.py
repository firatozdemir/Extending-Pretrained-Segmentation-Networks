# Copyright (C) Firat Ozdemir, ETH Zurich, 2019.
#Author: Firat Ozdemir, ETH Zurich, 2019, fozdemir@gmail.com

import logging
import os
import h5py
import numpy as np
import time
import tensorflow as tf
import argparse
import types

import architectures.unet_keras
import utils.model
import utils.utils
import external.background_generator
import external.image_utils


def main(args):
    allowed_experiment_types = ['lwfseg', 'aeiseg']
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--image_data", type=str, help="path to the hdf5 file with incremental data", default=None)
    parser.add_argument("--old_image_data", type=str, help="path to the old data for the exemplar set creation", default=None)
    parser.add_argument("-e", "--exemplar_image_filename", type=str, help="desired filename of the hdf5 file with exemplar images. Only relevant for incremental methods except LwfSeg", default=None)
    parser.add_argument("-e", "--logits_incremental_data", type=str, help="desired filename of the hdf5 file with logits of old classes for new data", default=None)
    parser.add_argument("-i", "--increment_level", type=str, help="current index of class-incremental stages. Start with 0 for initial training, and 1,2,3 for every new incremental stage. For vanilla network, enter 'default'", default='0')
    parser.add_argument("-v", "--verbosity", help="verbosity, default is False", action="store_true")
    parser.add_argument("-t", "--exp_type", type=str, help="method name, options: %s" % (allowed_experiment_types), default='lwfseg')
    parser.add_argument("--n_cer", type=int, help="number of certain samples to be gathered for exemplars. Default: 1000", default=1000)
    parser.add_argument("--n_rep", type=int, help="number of representative samples to be gathered for exemplars. Default: 100", default=100)
    parser.add_argument("--ckpt_path", type=str, help="path to the .ckpt file to load saved weights. Typically point to model with best validation dice",default=None)
    args = parser.parse_args()


    #Some handset parameters for readability
    cfg = types.SimpleNamespace()
    setattr(cfg, 'nlabels', 2)
    setattr(cfg, 'nlabels_old', 2)
    setattr(cfg, 'batch_size', 4)
    setattr(cfg, 'image_size', np.asarray([224, 224, ]))
    setattr(cfg, 'num_filters_first_layer', 32)
    num_train = 35 * cfg.batch_size
    setattr(cfg, 'inds_train', num_train)
    setattr(cfg, 'inds_train_old', num_train) #assigning the indices in a dummy fashion here.
    setattr(cfg, 'n_cer', args.n_cer)
    setattr(cfg, 'n_rep', args.n_rep)
    setattr(cfg, 'n_MC', 29)
    setattr(cfg, 'exp_type', args.exp_type)
    verbose = args.verbosity
    setattr(cfg, 'verbose', verbose)
    setattr(cfg, 'old_image_data', args.old_image_data)
    setattr(cfg, 'image_data', args.image_data)

    architecture_mods = args.increment_level
    setattr(cfg, 'architecture_mods', architecture_mods)

    if not cfg.exp_type in allowed_experiment_types:
        logging.error('Method name %s is not in allowed experiment types: %s' % (cfg.exp_type, allowed_experiment_types))
    if architecture_mods == 'default':
        increment_ind = -1
    else:
        increment_ind = int(architecture_mods)
        if increment_ind > 1:
            logging.warning(
                'This demo is hard-limited to a single incremental stage, however, it is trivial to extend to more.')
            increment_ind = 1

    setattr(cfg, 'increment_ind', verbose)

    ckpt = args.ckpt_path
    if cfg.exp_type in ['lwfseg', 'aeiseg']:
        filename_logits_incremental_data = args.logits_incremental_data
        if not os.path.isfile(filename_logits_incremental_data):
            logging.info('Soft targets do not exist. Will be computed now into: %s' % str(filename_logits_incremental_data))
            if cfg.image_data is not None:
                data = h5py.File(cfg.image_data, 'r')
            else:
                logging.warning('No incremental images were provided.')
                return
            inds_train = cfg.inds_train
            x_train2D = data['images'][inds_train, ...]
            y_train2D = data['masks'][inds_train, ...]
            class_weights = utils.utils.get_class_weights(gt=y_train2D)
            compute_logits(images=x_train2D, masks=None, indices=inds_train, nlabels=cfg.nlabels, filename=filename_logits_incremental_data,
                           checkpoint_path=ckpt, class_weights=class_weights, exp_config=cfg)
            data.close()
    if cfg.exp_type in ['aeiseg']:
        exemplar_info_filename = args.exemplar_image_filename
        logging.info('Going to compute exemplar samples for architecture_mod: %s, exp_type: %s. Save path:%s'
                     % (cfg.architecture_mods, cfg.exp_type, exemplar_info_filename))
        exemplar_path = os.path.dirname(exemplar_info_filename)
        if not os.path.isdir(exemplar_path):
            os.makedirs(exemplar_path)
        uncertainty_filepath = exemplar_path #save uncertainty scores in the same directory.
        compute_exemplar_samples(exp_type=cfg.exp_type, uncertainty_filepath=uncertainty_filepath,
                                 exemplar_path=exemplar_path, exp_config=cfg,
                                 checkpoint_path=ckpt, exemplar_info_filename=exemplar_info_filename)
        logging.info('Exemplar sample selection finished.')

def compute_exemplar_samples(exp_type, uncertainty_filepath, exemplar_path, exp_config, checkpoint_path, verbose=True, **kwargs):

    fname_exemplar_samples = kwargs.get('exemplar_info_filename', None)
    if fname_exemplar_samples is None:
        fname_exemplar_samples = os.path.join(exemplar_path, 'exemplar_C%d_R%d.hdf5' % (exp_config.n_cer, exp_config.n_rep))

    uncertainty_method = kwargs.get('uncertainty_method', 'mcdropout')
    if os.path.isfile(fname_exemplar_samples):
        logging.info('fname_exemplar_samples exists: %s' % (str(fname_exemplar_samples)))
        return
    if exp_type not in ['aeiseg', 'coriseg']:
        raise AssertionError('Unexpected exp_type: %s' % (exp_type))

    logging.info('exp type: %s\n#MC dropout for uncertainty computation: %d\n#samples uncertainty: %d\n#samples representative: %d'
                 % (exp_type, exp_config.n_MC, exp_config.n_cer, exp_config.n_rep))
    if uncertainty_method == 'mcdropout':
        fname_uncertainty = os.path.join(uncertainty_filepath, 'uncertainty.hdf5')
    else:
        raise AssertionError('This demo only allows for using MC Dropout variation as uncertainty metric')
    fname_image_descriptors = os.path.join(exemplar_path, 'image_descriptors.hdf5')

    fname_dist_mtx = os.path.join(exemplar_path, 'dist_mtx.hdf5')
    if uncertainty_method == 'mcdropout':
        fname_representative_set = os.path.join(exemplar_path, 'S_a_C%d_R%d.npz' % (exp_config.n_cer, exp_config.n_rep))
    else:
        raise AssertionError('only supporting mc dropout in this release.')
    # Load old dataset
    data_old = h5py.File(exp_config.old_image_data, "r")
    inds_train_old = exp_config.inds_train_old
    x_train2D, y_train2D = data_old['images'][inds_train_old, ...], data_old['masks'][inds_train_old, ...]

    class_weights = utils.utils.get_class_weights(gt=y_train2D)

    if os.path.isfile(fname_uncertainty): #compute uncertainty values
        logging.info('Uncertainty file %s exists, skipping..' % (fname_uncertainty))
    else:
        compute_uncertainty(images=x_train2D, filename=fname_uncertainty, nlabels=exp_config.nlabels_old, exp_config=exp_config, method=uncertainty_method,
                            dropout_rate=0.5, checkpoint_path=checkpoint_path, inds_train=inds_train_old)

    # find most certain n_cer samples.
    hdf5_file = h5py.File(fname_uncertainty, 'r')
    uncertainty_scores = np.asarray(hdf5_file['uncertainty_scores'])

    sample_has_lbl = check_if_lbl_exists(y=y_train2D)
    at_least_n_cer_samples_exist = [np.sum(sample_has_lbl[i, ...]) < exp_config.n_cer for i in range(exp_config.nlabels_old)] #check if there are enough samples with respective label
    if verbose:
        logging.info('shape of sample_has_lbl: %s\n shape of uncertainty_scores: %s' % (str(sample_has_lbl.shape), str(uncertainty_scores)))
    if np.any(at_least_n_cer_samples_exist):
        raise AssertionError('sample_has_lbl has samples with labels on less than %d: %s' % (exp_config.n_cer, str(at_least_n_cer_samples_exist)))

    indices_for_argsort = [np.arange(len(inds_train_old))[sample_has_lbl[i, ...]] for i in range(exp_config.nlabels_old)]
    uncertainty_scores_nolbl_samples_removed = [uncertainty_scores[sample_has_lbl[i, ...], i] for i in range(exp_config.nlabels_old)]
    argsort_uncertainty_scores_nolbl_samples_removed = [indices_for_argsort[i][np.argsort(uncertainty_scores_nolbl_samples_removed[i])] for i in range(exp_config.nlabels_old)]
    sorted_uncertainty_scores_nolbl_samples_removed = [uncertainty_scores[argsort_uncertainty_scores_nolbl_samples_removed[i], i] for i in range(exp_config.nlabels_old)]
    if verbose:
        logging.info('Available #samples for each label: %s' % (str([len(sorted_uncertainty_scores_nolbl_samples_removed[i])
                                                                     for i in range(exp_config.nlabels_old)])))
    inds_n_cer_most_certain_samples = np.asarray([argsort_uncertainty_scores_nolbl_samples_removed[i][:exp_config.n_cer] for i in range(exp_config.nlabels_old)])
    flat_uncertainty_index_list = np.unique(np.reshape(inds_n_cer_most_certain_samples, newshape=(-1)))

    if verbose:
        logging.info('Uncertainty scores for first 10 elements when GS lbl exists:\n%s' % (str([sorted_uncertainty_scores_nolbl_samples_removed[i][:10] for i in range(exp_config.nlabels_old)])))

    if exp_type == 'aeiseg': #compute image descriptors
        if os.path.isfile(fname_image_descriptors):  # compute uncertainty values
            logging.info('image_descriptors file %s exists, skipping..' % (fname_image_descriptors))
        else:
            compute_image_descriptors(images=x_train2D, filename=fname_image_descriptors,
                                      exp_config=exp_config, checkpoint_path=checkpoint_path,
                                      uncertainty_scores=uncertainty_scores, nlabels=exp_config.nlabels_old)
        if os.path.isfile(fname_dist_mtx):
            logging.info('fname_dist_mtx file %s exists, skipping..' % (fname_dist_mtx))
            ftmp = h5py.File(fname_dist_mtx, 'r')
            similarity_mtx = ftmp['similarity_mtx']
        else:
            similarity_mtx = compute_distance_matrix(filename=fname_image_descriptors, distance_metric='cosine_angle',
                                                     savename=fname_dist_mtx)

        if verbose:
            logging.info('similarity_mtx is in range: [%.5f, %.5f], shape: %s' % (np.min(similarity_mtx), np.max(similarity_mtx), str(np.shape(similarity_mtx))))
        similarity_mtx = similarity_mtx - np.min(similarity_mtx)
        similarity_mtx = similarity_mtx/np.max(similarity_mtx)
        dist_mtx = 1.0-(similarity_mtx)

    else:
        raise AssertionError('Other Incremental Methods are not released yet.')

    if os.path.isfile(fname_representative_set):  # compute uncertainty values
        logging.info('fname_representative_set file %s exists, skipping..' % (fname_representative_set))
        tmp_dict = np.load(fname_representative_set)['arr_0'].item()
        set_k = tmp_dict['set_k']
        set_dist_over_time = tmp_dict['set_dist_over_time']
    else:
        set_k, set_dist_over_time = max_set_cover(distance_mtx=dist_mtx, inds_most_certain=inds_n_cer_most_certain_samples, return_set_size=exp_config.n_rep)
        np.savez(fname_representative_set, {'set_k':set_k, 'set_dist_over_time':set_dist_over_time})

    flat_index_list = np.unique(np.reshape(set_k, newshape=(-1)))
    cond_rep_elm_not_in_unc = [elm_S_a not in flat_uncertainty_index_list for elm_S_a in flat_index_list]
    if np.any(cond_rep_elm_not_in_unc):
        raise AssertionError('representativeness set contains images of indices not from most uncertain indices. \nrep: %s, \nunc: %s\nElements are: %s'
                             % (str(flat_index_list), str(flat_uncertainty_index_list), str(flat_index_list[cond_rep_elm_not_in_unc])))
    #for each label, add the exemplar images / GT into an hdf5 file.
    images_exemplar = x_train2D[flat_index_list,...]
    masks_exemplar = y_train2D[flat_index_list,...]

    compute_logits(images=images_exemplar, masks=masks_exemplar, indices=flat_index_list, nlabels=exp_config.nlabels_old,
                   filename=fname_exemplar_samples, checkpoint_path=checkpoint_path, class_weights=class_weights, exp_config=exp_config)

def max_set_cover(distance_mtx, inds_most_certain, return_set_size, verbose=True):
    '''Function computes the max-set cover for a given distance confusion matrix, indices of uncertain samples, and number of representative samples to be picked.'''
    nsamples = distance_mtx.shape[0]
    nlabels = inds_most_certain.shape[0]
    n_cer = inds_most_certain.shape[1]
    max_set = []
    set_dist = []
    if return_set_size > nsamples:
        raise AssertionError('More samples than return_set_size is requested.')
    for ind_lbl in range(nlabels):
        t0 = time.time()
        inds_uncertain = inds_most_certain[ind_lbl]
        inds_argsort = np.argsort(inds_uncertain)
        inds_sorted = inds_uncertain[
            inds_argsort]  # note that array will be monotonically increasing index, and not monotonically increasing uncertainty
        S_a = []
        change_of_set_distance = []
        for i in range(return_set_size):
            if len(S_a) == 0:
                m_f = np.sum(a=distance_mtx, axis=1)
                elm = np.argmin(
                    m_f[inds_sorted])  # pick the min distance element among most certain K elements (S_c)
                S_a.append(inds_sorted[elm])
            else:
                mtx_tmp = distance_mtx[S_a, :]  # take current S_a, then we'll add the next best element.
                min_dist = np.inf
                min_dist_ind = -1
                for ind in range(n_cer):
                    ind_uncertain = inds_sorted[ind]
                    if ind_uncertain not in S_a:
                        tmp_S_a = np.concatenate(
                            (mtx_tmp, np.reshape(distance_mtx[ind_uncertain, :], newshape=(1, -1))), axis=0)
                        curr_dist = setDistance(tmp_S_a)
                        if curr_dist < min_dist:
                            min_dist = curr_dist
                            min_dist_ind = ind_uncertain
                if verbose:
                    logging.info('k_%d: current distance of S_a to S_u is %.3f' % (i, min_dist))
                change_of_set_distance.append(min_dist)
                S_a.append(min_dist_ind)
        set_dist.append(np.asarray(change_of_set_distance))
        max_set.append(np.asarray(S_a))
        if verbose:
            t1 = time.time()
            logging.info('Computation of max_set_cover took %.3fs for label %d' % (t1 - t0, ind_lbl))
    return np.asarray(max_set), np.asarray(set_dist)

def setDistance(mtx):
    '''Function computes the Big F of Set_0 (axis 0) and Set_1 (axis 1) where the mtx is the distance confusion matrix.'''
    F = np.sum(np.min(mtx, axis=0))
    return F

def check_if_lbl_exists(y):
    '''Function returns a bool array for each item and each unique label in the provided function'''
    labels = np.unique(y)
    return np.asarray([[np.any(y[i, ...] == lbl) for i in range(y.shape[0])] for lbl in labels])

def MSE(a,b):
    '''Function computes Mean squared error between a and b numpy.ndarrays'''
    return np.mean(np.square(a-b), keepdims=False)

def compute_distance_matrix(filename, distance_metric='cosine_angle', savename=None, verbose=True):
    hdf5_file = h5py.File(filename, "r")
    if distance_metric == 'cosine_angle':
        image_descriptors = hdf5_file['image_descriptors']
        if verbose:
            logging.info('image_descriptors shape: %s' % (str(image_descriptors.shape))) #shape: [#images, #channels]
        image_descriptors_normalized = image_descriptors/np.tile(np.reshape(
            np.linalg.norm(image_descriptors, axis=1), newshape=(-1,1)), reps=(1,image_descriptors.shape[1]))
        cosine_similarity_mtx = np.matmul(a=image_descriptors_normalized, b=image_descriptors_normalized.transpose())
        if savename is not None:
            d = h5py.File(savename, 'w')
            d.create_dataset(name='similarity_mtx', data=cosine_similarity_mtx, dtype=np.float32)
            d.close()
        return cosine_similarity_mtx

    else:
        raise AssertionError('This script only supports cosine angle distance metric between image latent representations.')

def compute_image_descriptors(images, filename, exp_config, nlabels, checkpoint_path, uncertainty_scores, verbose=True, **kwargs):
    hdf5_file = h5py.File(filename, "w")
    if len(images.shape) == 3:  # single-channel input
        num_input_channels = 1
    elif len(images.shape) == 4:  # multi-channel input
        num_input_channels = images.shape[3]
    else:
        raise AssertionError('Unsupported input')
    if len(images) < exp_config.batch_size:
        raise AssertionError('not enough images.')
    images_shp = images.shape

    hdf5_file.create_dataset(name='nlabels', data=nlabels, dtype=np.int32)

    total_time = 0
    start_time = time.time()

    g = tf.Graph()
    with g.as_default():
        image_tensor_shape = [exp_config.batch_size] + list(exp_config.image_size) + [num_input_channels]

        # Create placeholders for all necessary data input to TF Graph
        x_batch_pl = tf.placeholder(tf.float32, shape=image_tensor_shape, name='images')
        training_pl = tf.constant(False, dtype=tf.bool, shape=[], name='is_training_flag')
        dropout_training_pl = tf.constant(True, dtype=tf.bool, shape=[], name='dropout_training_flag')
        # Define inference graph operation
        model_obj = architectures.unet_keras.UNet_keras(images=x_batch_pl, nlabels=nlabels,
                                                       num_filters_first_layer=exp_config.num_filters_first_layer,
                                                       training=training_pl, architecture_mods=exp_config.architecture_mods)

        act_abstraction_layer = model_obj.abstraction_layer
        image_descriptor_op = tf.reduce_mean(act_abstraction_layer, axis=(1,2), keepdims=False) # shape: [batch_size, #channels]

        saver = tf.train.Saver(max_to_keep=1)

        init = tf.global_variables_initializer()

        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True  # Do not assign whole gpu memory, just use it on the go
        config.allow_soft_placement = True  # If a operation is not define it the default device, let it execute in another.
        config.gpu_options.per_process_gpu_memory_fraction = 1.0
        sess = tf.Session(config=config)

        sess.run(init)

        # Restore model weights
        saver.restore(sess, checkpoint_path)

        hdf5_file.create_dataset(name='uncertainty_scores', data=uncertainty_scores, dtype=np.float32)

        num_samples = images_shp[0]

        data_gen_train = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
            batch_size=exp_config.batch_size, images=images, masks=None, shuffle_samples=False,
            seed_keeper=None, augment_batch=False, num_input_channels=num_input_channels, return_sample_inds=True))

        num_total_iterations = int(np.ceil(num_samples / exp_config.batch_size))

        data = dict()
        # data['images'] = hdf5_file.create_dataset('images', shape=list(images.shape), dtype=np.float32)
        img_descriptors_shape = [num_samples] + image_descriptor_op.get_shape().as_list()[1:]
        if verbose:
            logging.info('img_descriptors_shape: %s' % (str(img_descriptors_shape)))
        data['image_descriptors'] = hdf5_file.create_dataset('image_descriptors', shape=img_descriptors_shape,
                                                              dtype=np.float32)

        train_index_counter = 0  # this is just a security measure to make sure generator indices match original dataset indices

        for ind in range(num_total_iterations):
            if verbose:
                logging.info('Processing minibatch %i out of %i.' % (ind + 1, num_total_iterations))

            x_batch, _, batch_inds = next(data_gen_train)
            if train_index_counter+exp_config.batch_size < images_shp[0]:
                ideal_batch_inds = np.arange(start=train_index_counter, stop=train_index_counter+exp_config.batch_size)
            else:
                ideal_batch_inds = np.arange(start=images_shp[0]-exp_config.batch_size, stop=images_shp[0])
                train_index_counter = images_shp[0]-exp_config.batch_size
            if not np.all(np.equal(batch_inds, ideal_batch_inds)):
                raise AssertionError('batch_inds not following good order.\nIdeal:\n%s\nReceived:\n%s' % (
                str(ideal_batch_inds), str(batch_inds)))
            train_index_counter = train_index_counter + exp_config.batch_size

            x_batch = x_batch.astype(np.float32)
            x_batch = np.reshape(x_batch, newshape=tuple(image_tensor_shape))

            image_descriptors = sess.run(image_descriptor_op, feed_dict={x_batch_pl: x_batch})

            counter_from = train_index_counter - exp_config.batch_size
            counter_to = train_index_counter
            if counter_to > images_shp[0]:
                counter_from = images_shp[0] - exp_config.batch_size
                counter_to = images_shp[0]

            data['image_descriptors'][counter_from:counter_to, ...] = np.asarray(image_descriptors).astype(np.float32)


            if ind != 0 and ind % 10 == 0:
                elapsed_time = time.time() - start_time
                total_time += elapsed_time
                start_time = time.time()
                logging.info('Evaluation of 10 minibatches took %f secs.' % elapsed_time)

        hdf5_file.close()
        logging.info('Successfully saved HDF5 file %s' % filename)
        sess.close()


def compute_uncertainty(images, filename, exp_config, inds_train, nlabels, checkpoint_path, method='mcdropout', dropout_rate=0.5,
                        **kwargs):
    if method not in ['mcdropout']:
        raise AssertionError(
            'Method needs to be mcdropout')

    num_mcdropout = kwargs.get('num_mcdropout', exp_config.n_MC)
    if num_mcdropout == None:
        raise AssertionError('Unknown num_mcdropout.')

    hdf5_file = h5py.File(filename, "w")
    hdf5_file.create_dataset(name='sample_indices', data=inds_train, dtype=np.int32)

    if len(images.shape) == 3:  # single-channel input
        num_input_channels = 1
    elif len(images.shape) == 4:  # multi-channel input
        num_input_channels = images.shape[3]
    if len(images) < exp_config.batch_size:
        raise AssertionError('Too few images.')
    images_shp = images.shape

    total_time = 0
    start_time = time.time()

    g = tf.Graph()
    with g.as_default():
        image_tensor_shape = [exp_config.batch_size] + list(exp_config.image_size) + [num_input_channels]

        # Create placeholders for all necessary data input to TF Graph
        x_batch_pl = tf.placeholder(tf.float32, shape=image_tensor_shape, name='images')
        training_pl = tf.constant(False, dtype=tf.bool, shape=[], name='is_training_flag')
        # dropout_training_pl = tf.constant(True, dtype=tf.bool, shape=[], name='dropout_training_flag')
        dropout_rate_pl = tf.constant(dropout_rate, dtype=tf.float32, shape=[], name='dropout_rate')
        # Define inference graph operation
        model_obj = architectures.unet_keras.UNet_keras(images=x_batch_pl, nlabels=nlabels,
                                                        num_filters_first_layer=exp_config.num_filters_first_layer,
                                                        training=training_pl, dropout_rate=dropout_rate_pl,
                                                        architecture_mods='incremental0')
        logits = model_obj.new_head(numClasses=nlabels, head_name='Head_0') #One needs to adapt code here for multiple incremental tasks
        sm_logits = tf.nn.softmax(logits)

        saver = tf.train.Saver(max_to_keep=1)

        init = tf.global_variables_initializer()

        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True  # Do not assign whole gpu memory, just use it on the go
        config.allow_soft_placement = True  # If a operation is not define it the default device, let it execute in another.
        config.gpu_options.per_process_gpu_memory_fraction = 1.0
        sess = tf.Session(config=config)

        sess.run(init)

        # Restore model weights
        saver.restore(sess, checkpoint_path)
        data_gen_train = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
            batch_size=exp_config.batch_size, images=images, masks=None, shuffle_samples=False,
            seed_keeper=None, augment_batch=False, num_input_channels=num_input_channels, return_sample_inds=True))

        num_total_iterations = int(np.ceil(images_shp[0] / exp_config.batch_size))

        data = dict()
        data['images'] = hdf5_file.create_dataset('images', list(images_shp), dtype=np.float32)
        if method == 'mcdropout':
            uncertainty_images_shp = list(images_shp[:3]) + [nlabels]
        else:
            raise AssertionError('script does not allow other uncertainty metrics.')
        data['uncertainty_images'] = hdf5_file.create_dataset('uncertainty_images', uncertainty_images_shp, dtype=np.float32)
        data['uncertainty_scores'] = hdf5_file.create_dataset('uncertainty_scores', [images_shp[0]] + [nlabels],
                                                              dtype=np.float32)
        data['averaged_uncertainty_scores'] = hdf5_file.create_dataset('averaged_uncertainty_scores',
                                                                       [images_shp[0]], dtype=np.float32)

        train_index_counter = 0  # this is just a security measure to make sure generator indices match original dataset indices

        for ind in range(num_total_iterations):
            logging.info('Processing minibatch %i out of %i.' % (ind + 1, num_total_iterations))

            x_batch, _, batch_inds = next(data_gen_train)
            ###
            if train_index_counter + exp_config.batch_size < images_shp[0]:
                ideal_batch_inds = np.arange(start=train_index_counter, stop=train_index_counter + exp_config.batch_size)
            else:
                ideal_batch_inds = np.arange(start=images_shp[0] - exp_config.batch_size, stop=images_shp[0])
                train_index_counter = images_shp[0] - exp_config.batch_size
            if not np.all(np.equal(batch_inds, ideal_batch_inds)):
                raise AssertionError('batch_inds not following good order.\nIdeal:\n%s\nReceived:\n%s' % (
                    str(ideal_batch_inds), str(batch_inds)))
            train_index_counter = train_index_counter + exp_config.batch_size

            x_batch = x_batch.astype(np.float32)
            x_batch = np.reshape(x_batch, newshape=tuple(image_tensor_shape))

            logit_preds = []
            for i in range(num_mcdropout):
                logit_preds.append(sess.run(sm_logits, feed_dict={x_batch_pl: x_batch}))

            logit_preds = np.asarray(logit_preds)  # shape: [#mcdropout, batch_size, width, height, nlabels]
            if method == 'mcdropout':
                uncertainty_images = np.var(logit_preds, axis=0,
                                            keepdims=False)  # shape: [Batch_size, width, height, nlabels ]
                uncertainty_scores = np.mean(uncertainty_images, axis=(1, 2),
                                             keepdims=False)  # shape: [batch_size, nlabels]
                uncertainty_scores_lbl_avg = np.mean(uncertainty_scores, axis=1,
                                                     keepdims=False)  # shape: [batch_size]
            else:
                raise AssertionError('Other metrics not allowed in this script.')

            counter_from = train_index_counter - exp_config.batch_size
            counter_to = train_index_counter
            if counter_to > images_shp[0]:
                counter_from = images_shp[0] - exp_config.batch_size
                counter_to = images_shp[0]

            data['images'][counter_from:counter_to, ...] = np.squeeze(x_batch).astype(np.float32)
            data['uncertainty_images'][counter_from:counter_to, ...] = np.asarray(uncertainty_images).astype(np.float32)
            data['uncertainty_scores'][counter_from:counter_to, ...] = np.asarray(uncertainty_scores).astype(np.float32)
            data['averaged_uncertainty_scores'][counter_from:counter_to, ...] = np.asarray(uncertainty_scores_lbl_avg).astype(np.float32)

            if ind != 0 and ind % 10 == 0:
                elapsed_time = time.time() - start_time
                total_time += elapsed_time
                start_time = time.time()
                logging.info('Evaluation of 10 minibatches took %f secs.' % elapsed_time)

        hdf5_file.close()
        logging.info('Successfully saved HDF5 file %s' % filename)
        sess.close()

def compute_logits(images, masks, exp_config, indices, nlabels, filename, checkpoint_path, dropout_rate=0.0, verbose=True,
                   **kwargs):
    if masks is None:
        class_weights = kwargs.get('class_weights', None)
    else:
        class_weights = kwargs.get('class_weights', utils.utils.get_class_weights(gt=masks))
    set_dist_over_time = kwargs.get('set_dist_over_time', None)
    hdf5_file = h5py.File(filename, "w")
    hdf5_file.create_dataset(name='indices', data=indices, dtype=np.int32)
    hdf5_file.create_dataset(name='class_weight', data=class_weights, dtype=np.float32)
    if set_dist_over_time is not None:
        hdf5_file.create_dataset(name='set_dist_over_time', data=set_dist_over_time, dtype=np.float32)

    if len(images.shape) == 3:  # single-channel input
        num_input_channels = 1
    elif len(images.shape) == 4:  # multi-channel input
        num_input_channels = images.shape[3]

    if len(images) < exp_config.batch_size:
        raise AssertionError('#images < batch_size')
    images_shp = images.shape

    data = dict()
    data['logits'] = hdf5_file.create_dataset('logits', shape=list(images_shp[:3]) + [nlabels], dtype=np.float32)
    data['images'] = hdf5_file.create_dataset('images', shape=list(images_shp), dtype=np.int32)
    if masks is not None:
        data['masks'] = hdf5_file.create_dataset('masks', shape=list(masks.shape), dtype=np.int32)

    total_time = 0
    start_time = time.time()

    g = tf.Graph()
    with g.as_default():
        image_tensor_shape = [exp_config.batch_size] + list(exp_config.image_size) + [num_input_channels]

        # Create placeholders for all necessary data input to TF Graph
        x_batch_pl = tf.placeholder(tf.float32, shape=image_tensor_shape, name='images')
        training_pl = tf.constant(False, dtype=tf.bool, shape=[], name='is_training_flag')
        dropout_training_pl = tf.constant(True, dtype=tf.bool, shape=[], name='dropout_training_flag')
        dropout_rate_pl = tf.constant(dropout_rate, dtype=tf.float32, shape=[], name='dropout_rate')
        # Define inference graph operation
        model_obj = architectures.unet_keras.UNet_keras(images=x_batch_pl, nlabels=nlabels,
                                                        num_filters_first_layer=exp_config.num_filters_first_layer,
                                                        training=training_pl, dropout_rate=dropout_rate_pl,
                                                        architecture_mods=exp_config.architecture_mods)

        logits = model_obj.new_head(numClasses=nlabels, head_name='Head_0') # Note that for supporting additional incremental stages, one needs to define all past heads to create soft targets.

        sm_logits = tf.nn.softmax(logits)

        saver = tf.train.Saver(max_to_keep=1)

        init = tf.global_variables_initializer()

        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True  # Do not assign whole gpu memory, just use it on the go
        config.allow_soft_placement = True  # If a operation is not define it the default device, let it execute in another.
        config.gpu_options.per_process_gpu_memory_fraction = 1.0
        sess = tf.Session(config=config)

        sess.run(init)

        # Restore model weights
        saver.restore(sess, checkpoint_path)

        data_gen_train = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
            batch_size=exp_config.batch_size, images=images, masks=masks, shuffle_samples=False,
            seed_keeper=None, augment_batch=False, num_input_channels=num_input_channels, return_sample_inds=True))

        num_total_iterations = int(np.ceil(images_shp[0] / exp_config.batch_size))

        if verbose:
            logging.info('There are %d images to be inferenced' % (images_shp[0]))

        train_index_counter = 0  # this is just a security measure to make sure generator indices match original dataset indices

        for ind in range(num_total_iterations):
            logging.info('Processing minibatch %i out of %i.' % (ind + 1, num_total_iterations))

            x_batch, y_batch, batch_inds = next(data_gen_train)
            if train_index_counter + exp_config.batch_size < images_shp[0]:
                ideal_batch_inds = np.arange(start=train_index_counter, stop=train_index_counter + exp_config.batch_size)
            else: #if dataset is not a multiple of batch size.
                ideal_batch_inds = np.arange(start=images_shp[0] - exp_config.batch_size, stop=images_shp[0])
                train_index_counter = images_shp[0] - exp_config.batch_size
            if not np.all(np.equal(batch_inds, ideal_batch_inds)):
                raise AssertionError('batch_inds not following good order.\nIdeal:\n%s\nReceived:\n%s' % (
                    str(ideal_batch_inds), str(batch_inds)))
            train_index_counter = train_index_counter + exp_config.batch_size

            x_batch = x_batch.astype(np.float32)
            x_batch = np.reshape(x_batch, newshape=tuple(image_tensor_shape))

            np_sm_logits = sess.run(sm_logits, feed_dict={x_batch_pl: x_batch})

            counter_from = train_index_counter - exp_config.batch_size
            counter_to = train_index_counter
            if counter_to > images_shp[0]:
                counter_from = images_shp[0] - exp_config.batch_size
                counter_to = images_shp[0]

            data['images'][counter_from:counter_to,...] = np.squeeze(x_batch).astype(np.float32)
            data['logits'][counter_from:counter_to,...] = np.asarray(np_sm_logits, dtype=np.float32)
            if masks is not None:
                data['masks'][counter_from:counter_to,...] = np.squeeze(y_batch).astype(np.float32)

            if ind != 0 and ind % 10 == 0:
                elapsed_time = time.time() - start_time
                total_time += elapsed_time
                start_time = time.time()
                logging.info('Evaluation of 10 minibatches took %f secs.' % elapsed_time)

        hdf5_file.close()
        logging.info('Successfully saved HDF5 file %s' % filename)
        sess.close()

if __name__ == "__main__":
    # tf.app.run()
    main(0)