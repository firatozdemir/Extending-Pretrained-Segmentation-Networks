# Copyright (C) Firat Ozdemir, ETH Zurich, 2019.
#Author: Firat Ozdemir, ETH Zurich, 2018, fozdemir@gmail.com

import logging
import os
import argparse
import h5py
import numpy as np
import time
import tensorflow as tf

import architectures.unet_keras
import utils.model
import utils.utils
import external.background_generator
import external.image_utils

def main(args):
    if tf.__version__[:4] != '1.12':
        logging.warning('Warning, your TF version %s is different than 1.12' % (tf.__version__))
    allowed_experiment_types = ['lwfseg', 'aeiseg']
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--log_dir", type=str, help="Path to log TF events", default='./logs')
    parser.add_argument("-d", "--image_data", type=str, help="path to the hdf5 file with images", default=None)
    parser.add_argument("-e", "--exemplar_image_data", type=str, help="path to the hdf5 file with exemplar images. Only relevant for incremental methods except LwfSeg", default=None)
    parser.add_argument("-e", "--logits_incremental_data", type=str, help="path to the hdf5 file with logits of old classes for new data", default=None)
    parser.add_argument("-i", "--increment_level", type=str, help="current index of class-incremental stages. Start with 0 for initial training, and 1,2,3 for every new incremental stage. For vanilla network, enter 'default'", default='0')
    parser.add_argument("-v", "--verbosity", help="verbosity, default is False", action="store_true")
    parser.add_argument("-t", "--exp_type", type=str, help="method name, options: %s" % (allowed_experiment_types), default='lwfseg')
    parser.add_argument("-r", "--continue_run", help="continue training in directory, defaults to False", action="store_true")
    parser.add_argument("--ckpt_path", type=str, help="path to the .ckpt file to load saved weights. Either last checkpoint before training was cut prematurely or best validation dice for incrementing to new classes",default=None)
    parser.add_argument("--h5filename_initialdata", type=str, help="path to the old data for the validation set in case the training is currently being done on an incremental set.", default=None)
    args = parser.parse_args()
    verbose = args.verbosity
    exp_type = args.exp_type
    if args.image_data is not None:
        data = h5py.File(args.image_data, 'r')
    else:
        logging.warning('No images were provided.')
        return
    if args.exemplar_image_data is not None:
        data_exemplar = h5py.File(args.exemplar_image_data, 'r')
    else:
        data_exemplar = None
    continue_run = args.continue_run
    init_checkpoint_path = args.ckpt_path
    init_step = 0
    if continue_run and init_checkpoint_path is not None:
        init_step = int(init_checkpoint_path.split('/')[-1].split('-')[-1]) + 1 #Getting the optimization step before training got killed.
    log_dir = args.log_dir
    if not os.path.isdir(log_dir):
        if verbose:
            logging.info('Creating directory %s for logs' % log_dir)
        os.mkdir(log_dir)

    frozen_model_incremental_data_logits_filename = args.logits_incremental_data
    h5_filename_initial = args.h5filename_initialdata


    train_ratio_exemplar_vs_new = 0.5
    if exp_type == 'lwfseg':
        train_ratio_exemplar_vs_new = -1.

    logging.info('\n\n\n\n\n\nIMPORTANT NOTICE\n\n\n\n\n\nThe following script is only to give an overview of the proposed method. The fully functional code will be made available after necessary cleanup.')
    #Some parameters for this script. #TODO: move to a config file.
    observe_validation_set_for_all_data = True #Requires access to old data & class for the validation set
    seed_keeper = utils.utils.SeedKeeper(initial_seed=1991)
    augment_batch = True
    do_rotations = False
    do_scaleaug = True
    do_fliplr = True
    is_row_column_flipped = True
    train_eval_frequency = 10
    val_eval_frequency = 10
    max_steps = 20000
    max_epochs = 1000
    learning_rate=1.e-3
    dropout_rate=0.5
    num_filters_first_layer = 32
    batch_size=4
    num_train = 35*batch_size
    num_valid = 5*batch_size
    image_size = np.asarray([224,224])
    nlabels=2
    nlabels_initial = 2
    architecture_mods = args.increment_level


    if not exp_type in allowed_experiment_types:
        logging.error('Method name %s is not in allowed experiment types: %s' % (exp_type, allowed_experiment_types))
    if architecture_mods == 'default':
        increment_ind = -1
        raise AssertionError('This demo is not built for default UNet configuration. For compared conventional methods, set "architecture_mods" to 0')
    else:
        increment_ind = int(architecture_mods)
        if increment_ind > 1:
            logging.warning('This demo is hard-limited to a single incremental stage, however, it is trivial to extend to more.')
            increment_ind = 1


    inds_train = np.arange(num_train)
    inds_validation = np.arange(num_train, num_valid)
    x_train2D, y_train2D = data['images'][inds_train, ...], data['masks'][inds_train, ...]
    x_validation2D, y_validation2D = data['images'][inds_validation, ...], data['masks'][inds_validation, ...]
    num_elements = x_train2D.shape[0]

    # Compute weight for each class based on training sample label count
    class_weights = utils.utils.get_class_weights(gt=y_train2D, verbose=verbose)

    if increment_ind > 0:
        if observe_validation_set_for_all_data: #Load validation set from all increments for observing the convergence.
            data_initial = h5py.File(h5_filename_initial, "r")
            inds_validation_initial = inds_validation
            y_validation2D_initial = data_initial['masks'][inds_validation_initial, ...]
            stacked_y_validation2D = [y_validation2D_initial, y_validation2D]  # 0: exemplar, 1:incremental1
        if exp_type == 'lwfseg':
            if data_exemplar is not None:
                class_weights_initial = np.asarray(data_exemplar['class_weight']) # Notice for LwfSeg we just get class weights for the old classes, no actual image content.
            else:  # If not stored, will have regular cross-entropy loss
                class_weights_initial = np.ones((nlabels_initial,))/float(nlabels_initial)


        elif exp_type != 'lwfseg': #there must be exemplars stored from old datasets
            inds_exemplar = data_exemplar['indices']
            x_train2D_exemplar, y_train2D_exemplar = data_exemplar['images'], data_exemplar['masks']
            sm_logits_exemplar_frozen = data_exemplar['logits']

            class_weights_initial = np.asarray(data_exemplar['class_weight'])

            if verbose:
                logging.info('Class labels: exemplar data: %s; new data: %s' % (str(np.unique(y_train2D_exemplar)),
                                                                                str(np.unique(y_train2D))))

        #Now load the surrogate targets of old classes for new images (teacher network predictions)
        frozen_logits = h5py.File(frozen_model_incremental_data_logits_filename, 'r')
        sm_logits_incremental_frozen = frozen_logits['logits']  # contains all train_inds from exp_config.increment1()

    image_tensor_shape = [batch_size] + list(image_size) + [1]
    mask_tensor_shape = [batch_size] + list(image_size)
    if architecture_mods >0:
        frozen_logits_tensor_shape = [batch_size] + list(image_size) + [nlabels]

    # build model into the default graph
    g = tf.Graph()
    with g.as_default():

        x_batch_pl = tf.placeholder(tf.float32, shape=image_tensor_shape, name='images')  # current or exemplar
        y_batch_pl = tf.placeholder(tf.uint8, shape=mask_tensor_shape, name='labels')  # current or exemplar (altough not used for training if exemplar)
        training_pl = tf.placeholder(tf.bool, shape=[], name='is_training_flag')
        dropout_rate_pl = tf.placeholder(dtype=tf.float32, shape=[], name='dropout_rate')
        learning_rate_pl = tf.placeholder(tf.float32, shape=[], name='learning_rate')
        if architecture_mods > 0:
            sm_logits_frozen_pl = tf.placeholder(tf.float32, shape=frozen_logits_tensor_shape, name='sm_logits_frozen')  # logits of Head_0 for both current or exemplar


        model_obj = architectures.unet_keras.UNet_keras(images=x_batch_pl, nlabels=nlabels,
                                               num_filters_first_layer=num_filters_first_layer,
                                               training=training_pl, dropout_rate=dropout_rate_pl,
                                               architecture_mods=architecture_mods)
        if increment_ind == 0:
            logits = model_obj.new_head(numClasses=nlabels, head_name='Head_%d' % (str(increment_ind)))
            model_obj.model = tf.keras.Model(inputs=model_obj.krs_inputs, outputs=logits)
        elif increment_ind > 0:
            logits_initial = model_obj.new_head(numClasses=nlabels, head_name='Head_0') # This line can be looped with little modification for multiple incremental stages.
            logits = model_obj.new_head(numClasses=nlabels, head_name='Head_%d' % (str(increment_ind)))
            model_obj.model = tf.keras.Model(inputs=model_obj.krs_inputs, outputs=[logits_initial, logits])
        else:
            raise AssertionError('Wrong increment_ind.')
        if verbose:
            print(model_obj.model.summary())

        # Define the logits loss graph op(s)
        loss_segmentation = utils.model.weighted_cross_entropy_loss(logits=logits, labels=y_batch_pl,
                                         nlabels=nlabels,class_weights=class_weights)
        summary_loss_segmentation = tf.summary.scalar('loss_segmentation', loss_segmentation)
        loss_total = loss_segmentation
        if increment_ind > 0:
            loss_distillation = utils.model.weighted_cross_entropy_loss(logits=logits_initial, labels=sm_logits_frozen_pl,
                                                            nlabels=nlabels_initial,
                                                            class_weights=class_weights_initial,
                                                            convertlabels2onehot=False)

            loss_total = loss_total + loss_distillation
            summary_loss_distillation = tf.summary.scalar('loss_distillation', loss_distillation)

        # Export computed loss to TensorBoard
        summary_loss_total = tf.summary.scalar('loss_total', loss_total)

        if increment_ind > 0:
            summary_loss_new_data = tf.summary.scalar('loss_from_new_data_track', loss_total)
            if exp_type != 'lwfseg':
                summary_loss_exemplar_data = tf.summary.scalar('loss_from_exemplar_track', loss_total)

        # Define the backprop op
        if increment_ind == 0:
            train_op = utils.model.optimizer_step(loss=loss_total, learning_rate=learning_rate_pl)
        elif increment_ind > 0:
            list_vars_head0 = model_obj.body_global_variables + model_obj.additional_global_variables['Head_0']
            list_ops_head0 = model_obj.body_update_ops + model_obj.additional_update_ops['Head_0']

            train_op_distillation = utils.model.optimizer_step(loss=loss_distillation,
                                                               learning_rate=learning_rate_pl,
                                                               var_list=list_vars_head0, update_ops=list_ops_head0)
            train_op_segmentation = utils.model.optimizer_step(loss=loss_segmentation,
                                                                 learning_rate=learning_rate_pl)

        # Define op to evaluate input im to y_batch
        eval_loss = utils.model.evaluate(logits=logits, labels=y_batch_pl, images=x_batch_pl,
                                         nlabels=nlabels,class_weights=class_weights)

        if increment_ind > 0:
            eval_loss_initial = utils.model.evaluate(logits=logits_initial, labels=y_batch_pl, images=x_batch_pl,
                                                     nlabels=nlabels, class_weights=class_weights)

        if increment_ind == 0:
            summary = tf.summary.merge([summary_loss_total, summary_loss_segmentation])
        elif increment_ind > 0:
            summary = tf.summary.merge([summary_loss_total, summary_loss_segmentation, summary_loss_distillation], name='summary')
            summary_new = tf.summary.merge([summary, summary_loss_new_data], name='summary_new')
            if exp_type != 'lwfseg':
                # add all summaries for exemplar data
                summary_exemplar = tf.summary.merge([summary, summary_loss_exemplar_data], name='summary_exemplar')




        # Add the variable initializer Op.
        init = tf.global_variables_initializer()

        # Create a saver for writing training checkpoints.
        max_to_keep = 5
        if increment_ind > 0 and not continue_run:  # not going to load Head_1 weights
            var_list = list_vars_head0
            if verbose:
                logging.info('Variable list from body and Head 0:\n%s' % (str(var_list)))
            saver_restore = tf.train.Saver(var_list=var_list, max_to_keep=max_to_keep, name='saver_body_and_Head_0')
        else:
            saver_restore = tf.train.Saver(max_to_keep=max_to_keep, name='saver_body_and_head_s_')
        saver = tf.train.Saver(max_to_keep=max_to_keep, name='saver_body_and_head_s_')
        saver_best_dice = tf.train.Saver()

        if verbose:
            #Print the trainable variables
            tf.contrib.slim.model_analyzer.analyze_vars(tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES),
                                                        print_info=True)

        # Create a session for running Ops on the Graph.
        config = tf.ConfigProto()
        # Do not assign whole gpu memory, just use it on the go
        config.gpu_options.allow_growth = True
        # If a operation is not define it the default device, let it execute in another.
        config.allow_soft_placement = True
        config.gpu_options.per_process_gpu_memory_fraction = 1.
        sess = tf.Session(config=config)

        # Instantiate a SummaryWriter to output summaries and the Graph.
        summary_writer = tf.summary.FileWriter(log_dir, sess.graph)

        # Define any additional data to be exported to Tensorboard during training.
        val_error_ = tf.placeholder(tf.float32, shape=[], name='val_error')
        val_error_summary = tf.summary.scalar('validation_loss', val_error_)

        val_dice_ = tf.placeholder(tf.float32, shape=[], name='val_dice')
        val_dice_summary = tf.summary.scalar('validation_dice', val_dice_)

        train_error_ = tf.placeholder(tf.float32, shape=[], name='train_error')
        train_error_summary = tf.summary.scalar('training_loss', train_error_)

        train_dice_ = tf.placeholder(tf.float32, shape=[], name='train_dice')
        train_dice_summary = tf.summary.scalar('training_dice', train_dice_)

        train_summary = tf.summary.merge([train_error_summary, train_dice_summary])
        val_summary = tf.summary.merge([val_error_summary, val_dice_summary])

        if increment_ind > 0:  # for Head_0 when doing incremental training.
            val_error_initial_ = tf.placeholder(tf.float32, shape=[], name='val_error_Head_0')
            val_error_initial_summary = tf.summary.scalar('validation_loss_Head_0', val_error_initial_)

            val_dice_initial_ = tf.placeholder(tf.float32, shape=[], name='val_dice_Head_0')
            val_dice_initial_summary = tf.summary.scalar('validation_dice_Head_0', val_dice_initial_)

            val_error_new_ = tf.placeholder(tf.float32, shape=[], name='val_error_Head_1')
            val_error_new_summary = tf.summary.scalar('validation_loss_Head_1', val_error_new_)

            val_dice_new_ = tf.placeholder(tf.float32, shape=[], name='val_dice_Head_1')
            val_dice_new_summary = tf.summary.scalar('validation_dice_Head_1', val_dice_new_)


            if exp_type != 'lwfseg':
                train_error_initial_ = tf.placeholder(tf.float32, shape=[], name='frozen_logits_exemplar_loss_Head_0')
                train_error_initial_summary = tf.summary.scalar('frozen_logits_exemplar_loss_Head_0',
                                                                train_error_initial_)

                train_dice_initial_ = tf.placeholder(tf.float32, shape=[], name='frozen_logits_exemplar_dice_Head_0')
                train_dice_initial_summary = tf.summary.scalar('frozen_logits_exemplar_dice_Head_0',
                                                               train_dice_initial_)

                train_summary_initial = tf.summary.merge([train_error_initial_summary, train_dice_initial_summary])

            val_summary_initial = tf.summary.merge([val_error_initial_summary, val_dice_initial_summary])
            val_summary_new = tf.summary.merge([val_error_new_summary, val_dice_new_summary])

            # Run the Op to initialize the variables.
            sess.run(init)

        if continue_run or architecture_mods == 'incremental1':
            # Restore session
            saver_restore.restore(sess, init_checkpoint_path)
        step = init_step
        if step != 0:
            logging.info('%d more steps to train.' % (max_steps - step))

        best_dice = 0
        curr_lr = learning_rate

        if increment_ind == 0 or exp_type == 'lwfseg':
            num_total_iterations = int(np.ceil(x_train2D.shape[0] / batch_size))
        elif increment_ind > 0:
            num_total_iterations = int(np.max((np.ceil(x_train2D.shape[0] / batch_size),
                                               np.ceil(x_train2D_exemplar.shape[0] / batch_size))))
        else:
            raise AssertionError('Unexpected value for increment_ind.')

        ex_counter, new_counter = 0, 0

        # Start Training
        for epoch in range(max_epochs):

            # Create a generator to fetch training image and masks
            if increment_ind > 0:
                data_gen_train = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
                    batch_size=batch_size, images=x_train2D, masks=y_train2D, shuffle_samples=True,
                    seed_keeper=seed_keeper, augment_batch = augment_batch, do_rotations = do_rotations,
                    do_scaleaug=do_scaleaug, do_fliplr = do_fliplr, is_row_column_flipped = is_row_column_flipped,
                    num_input_channels=1, return_sample_inds=True,
                    num_total_iterations=num_total_iterations, supplementary_images=sm_logits_incremental_frozen))
            else: #increment_ind == 0
                data_gen_train = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
                    batch_size=batch_size, images=x_train2D, masks=y_train2D, shuffle_samples=True,
                    seed_keeper=seed_keeper, augment_batch = augment_batch, do_rotations = do_rotations,
                    do_scaleaug=do_scaleaug, do_fliplr = do_fliplr, is_row_column_flipped = is_row_column_flipped,
                    num_input_channels=1, return_sample_inds=True,
                    num_total_iterations=num_total_iterations))

            if increment_ind > 0 and exp_type != 'lwfseg':
                # Create a generator to fetch training image and masks
                data_gen_train_exemplar = external.background_generator.BackgroundGenerator(
                    utils.utils.generator_hdf5_samples(
                        batch_size=batch_size, images=x_train2D_exemplar, masks=y_train2D_exemplar,
                        shuffle_samples=True, seed_keeper=seed_keeper,
                        augment_batch=augment_batch, do_rotations=do_rotations,
                        do_scaleaug=do_scaleaug, do_fliplr=do_fliplr, is_row_column_flipped=is_row_column_flipped,
                        num_input_channels=1, return_sample_inds=True,
                        num_total_iterations=num_total_iterations, supplementary_images=sm_logits_exemplar_frozen))

            logging.info('EPOCH %d' % epoch)

            # Train for each minibatch of in the epoch
            for epoch_step_count in range(num_total_iterations):

                if increment_ind == 0:
                    x_batch, y_batch, _ = next(data_gen_train)
                elif increment_ind > 0:
                    if seed_keeper.prng.rand() > train_ratio_exemplar_vs_new:
                        alt_ind = 1
                        new_counter += 1
                    else:
                        alt_ind = 0
                        ex_counter += 1

                    if alt_ind == 0:  # exemplar_data
                        x_batch, y_batch, sm_logits_frozen, inds_batch = next(data_gen_train_exemplar)

                    else:  # new data
                        x_batch, y_batch, sm_logits_frozen, inds_batch = next(data_gen_train)


                start_time = time.time()

                feed_dict = {
                    x_batch_pl: x_batch,
                    y_batch_pl: y_batch,
                    learning_rate_pl: curr_lr,
                    training_pl: True,
                    dropout_rate_pl: dropout_rate
                }

                if increment_ind > 0:
                    feed_dict[sm_logits_frozen_pl] = sm_logits_frozen

                # Execute forward pass
                if increment_ind == 0:
                    _, loss_value = sess.run([train_op, loss_total], feed_dict=feed_dict)
                elif increment_ind > 0:
                    if alt_ind == 0:  # exemplar data
                        _, loss_value_distillation = sess.run([train_op_distillation, loss_distillation],
                                                              feed_dict=feed_dict)  # train_op_distillation uses frozen logits placeholder
                    else:  # new data
                        _, _, loss_value_segmentation, loss_value_distillation = sess.run(
                            [train_op_segmentation, train_op_distillation, loss_segmentation,loss_distillation],
                            feed_dict=feed_dict)

                duration = time.time() - start_time

                # Write the summaries and print an overview fairly often.
                if step % 10 == 0:
                    # Print status to stdout.
                    if increment_ind == 0:
                        logging.info('E: %d, Step %d: loss = %.2f (%.3f sec)' % (epoch, step, loss_value, duration))
                        # Update the events file.
                        summary_str = sess.run(summary, feed_dict=feed_dict)
                        summary_writer.add_summary(summary_str, step)
                    elif increment_ind > 0:
                        if alt_ind == 0:  # exemplar data
                            logging.info(
                                'E: %d, Step %d: Exemplar data: losses (distillation) = %.3f (%.3f sec)' % (epoch,
                                                                                                            step,
                                                                                                            loss_value_distillation,
                                                                                                            duration))
                        elif alt_ind == 1:  # new data
                            if exp_type != 'finetune':
                                logging.info(
                                    'E: %d, Step %d: New data: losses (classification) = %.3f, (distillation) = %.3f (%.3f sec)' %
                                    (epoch, step, loss_value_segmentation, loss_value_distillation, duration))
                            else:  # finetuning
                                logging.info('E: %d, Step %d: New data: losses (classification) = %.3f (%.3f sec)' %
                                             (epoch, step, loss_value_segmentation, duration))

                        # Update the events file.
                        if alt_ind == 0:  # exemplar data
                            summary_str = sess.run(summary_exemplar, feed_dict=feed_dict)
                            summary_writer.add_summary(summary_str, step)
                        elif alt_ind == 1:
                            summary_str = sess.run(summary_new, feed_dict=feed_dict)
                            summary_writer.add_summary(summary_str, step)
                    summary_writer.flush()

                # Evaluate and export current performance for the metrics defined above (note that a more accurate evaluation would be to go through complete training data and not just this minibatch)
                if increment_ind == 0:
                    if (step + 1) % train_eval_frequency == 0:
                        logging.info('Training Data Eval:')
                        feed_dict = {x_batch_pl: x_batch,
                                     y_batch_pl: y_batch,
                                     training_pl: False,
                                     dropout_rate_pl: 0.0}
                        train_loss, train_dice = sess.run(eval_loss, feed_dict=feed_dict)
                        logging.info('  Average loss: %0.04f, average dice: %0.04f' % (train_loss, train_dice))
                        train_summary_msg = sess.run(train_summary, feed_dict={train_error_: train_loss,
                                                                               train_dice_: train_dice})
                        summary_writer.add_summary(train_summary_msg, step)
                elif increment_ind > 0:
                    if alt_ind == 0 and ex_counter % train_eval_frequency == 0:  # old/exemplar data
                        logging.info('Training Data Eval:')
                        feed_dict_tmp = {x_batch_pl: x_batch,
                                         y_batch_pl: y_batch,
                                         training_pl: False,  # Some bug with batch_normalization here for Test phase
                                         dropout_rate_pl: 0.0}
                        train_loss_ex, train_dice_ex = sess.run(eval_loss_initial,
                                                                feed_dict=feed_dict_tmp)  # check Head_0 only as we have no GT for Head_1
                        logging.info('Exemplar Classes:')
                        logging.info('Average loss: %0.04f, average dice: %0.04f' % (train_loss_ex, train_dice_ex))
                        str_dice_initial = sess.run(train_summary_initial,
                                                    feed_dict={train_dice_initial_: train_dice_ex,
                                                               train_error_initial_: train_loss_ex})  # training dice of Head_0
                        summary_writer.add_summary(str_dice_initial, step)
                        # str_initial_summary = sess.run(img_ex_summary, feed_dict=feed_dict_tmp) #tensorboard image summaries for Head_0
                        # summary_writer.add_summary(str_initial_summary, step)
                        summary_writer.flush()

                    if alt_ind == 1 and new_counter % train_eval_frequency == 0:  # new data
                        logging.info('Training Data Eval:')
                        feed_dict_tmp = {x_batch_pl: x_batch,
                                         y_batch_pl: y_batch,
                                         training_pl: False,  # Some bug with batch_normalization here for Test phase
                                         dropout_rate_pl: 0.0}
                        train_loss_new, train_dice_new = sess.run(eval_loss, feed_dict=feed_dict_tmp)  # Check Head_1
                        logging.info('New Classes:')
                        logging.info('Average loss: %0.04f, average dice: %0.04f' % (train_loss_new, train_dice_new))
                        str_dice_new = sess.run(train_summary, feed_dict={train_dice_: train_dice_new,
                                                                          train_error_: train_loss_new})
                        summary_writer.add_summary(str_dice_new, step)
                        summary_writer.flush()

                if (step + 1) % val_eval_frequency == 0:
                    checkpoint_file = os.path.join(log_dir, 'model.ckpt')
                    saver.save(sess, checkpoint_file, global_step=step)

                    # Evaluate and export the performance of validation set of the model so far.
                if increment_ind == 0:
                    if (step + 1) % val_eval_frequency == 0:

                        data_gen_val = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
                            batch_size=batch_size, images=x_validation2D, masks=y_validation2D, shuffle_samples=True,
                            seed_keeper=seed_keeper, augment_batch=False, num_input_channels=1)
                        )

                        # Evaluate against the validation set (note that if you want to have different minibatch sizes, you'll need separate placeholders)
                        logging.info('Validation Data Eval:')
                        [val_loss, val_dice] = eval_on_data(sess,eval_loss,x_batch_pl,y_batch_pl,training_pl,dropout_rate_pl,
                                                       data_gen_val)

                        val_summary_msg = sess.run(val_summary, feed_dict={val_error_: val_loss, val_dice_: val_dice}
                                                   )
                        summary_writer.add_summary(val_summary_msg, step)
                        if val_dice > best_dice:
                            best_dice = val_dice
                            best_file = os.path.join(
                                log_dir, 'model_best_dice.ckpt')
                            saver_best_dice.save(sess, best_file, global_step=step)
                            logging.info(
                                'Found new best dice on validation set! - %f -  Saving model_best_dice.ckpt' % val_dice)

                elif increment_ind > 0:
                    if alt_ind == 0 and ex_counter % val_eval_frequency == 0:  # Evaluate the branch Head_0 only
                        data_gen_val = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
                            batch_size=batch_size, images=x_validation2D,
                            masks=stacked_y_validation2D[alt_ind], shuffle_samples=True,
                            seed_keeper=seed_keeper, augment_batch=False, num_input_channels=1))

                        # Evaluate against the validation set (note that if you want to have different minibatch sizes, you'll need separate placeholders)
                        [val_loss, val_dice] = eval_on_data(sess,eval_loss_initial,x_batch_pl,y_batch_pl,training_pl,
                                                       dropout_rate_pl,data_gen_val)

                        # val_dice_avg[alt_ind] = val_dice
                        logging.info('Validation Data Eval (Only Head_0): Dice: %.4f' % val_dice)

                        val_summary_msg = sess.run(val_summary_initial,
                                                   feed_dict={val_error_initial_: val_loss, val_dice_initial_: val_dice}
                                                   )
                        summary_writer.add_summary(val_summary_msg, step)

                    if alt_ind == 1 and new_counter % val_eval_frequency == 0:  # Evaluate for both Head_0 and Head_1, respectively
                        data_gen_val_initial = external.background_generator.BackgroundGenerator(
                            utils.utils.generator_hdf5_samples(
                                batch_size=batch_size, images=x_validation2D,
                                masks=stacked_y_validation2D[0], shuffle_samples=True,
                                seed_keeper=seed_keeper, augment_batch=False, num_input_channels=1))

                        # Evaluate against the validation set (note that if you want to have different minibatch sizes, you'll need separate placeholders)
                        logging.info('Validation Data Eval (Both Heads):')
                        [val_loss_initial, val_dice_initial] = eval_on_data(sess,eval_loss_initial,x_batch_pl,
                                                                       y_batch_pl,training_pl,dropout_rate_pl,
                                                                       data_gen_val_initial)

                        val_dice_tmp = val_dice_initial / 2.
                        val_loss_tmp = val_loss_initial / 2.

                        data_gen_val = external.background_generator.BackgroundGenerator(utils.utils.generator_hdf5_samples(
                            batch_size=batch_size, images=x_validation2D,
                            masks=stacked_y_validation2D[1], shuffle_samples=True,
                            seed_keeper=seed_keeper, augment_batch=False, num_input_channels=1))

                        # Evaluate against the validation set (note that if you want to have different minibatch sizes, you'll need separate placeholders)
                        [val_loss, val_dice] = eval_on_data(sess,eval_loss,x_batch_pl,y_batch_pl,training_pl,
                                                       dropout_rate_pl,data_gen_val)
                        logging.info('Validation Data Eval (new): Dice: %.4f' % val_dice)

                        val_dice_tmp += val_dice / 2.
                        val_loss_tmp += val_loss / 2.

                        val_summary_msg = sess.run(val_summary,
                                                   feed_dict={val_error_: val_loss_tmp, val_dice_: val_dice_tmp})
                        summary_writer.add_summary(val_summary_msg, step)
                        val_summary_msg = sess.run(val_summary_initial,
                                                   feed_dict={val_error_initial_: val_loss_initial,
                                                              val_dice_initial_: val_dice_initial})
                        summary_writer.add_summary(val_summary_msg, step)
                        val_summary_msg = sess.run(val_summary_new,
                                                   feed_dict={val_error_new_: val_loss, val_dice_new_: val_dice})
                        summary_writer.add_summary(val_summary_msg, step)

                        if val_dice_tmp > best_dice:
                            best_dice = val_dice_tmp
                            best_file = os.path.join(log_dir, 'model_best_dice.ckpt')
                            saver_best_dice.save(sess, best_file, global_step=step)
                            logging.info(
                                'Found new best dice on validation set! - %s, avg: %.5f -  Saving model_best_dice.ckpt'
                                % (str([val_dice_initial, val_dice]), best_dice))

                    # Single learning step successfully completed, we can now save the source code.
                if step >= max_steps:
                    sess.close()
                    g.finalize()
                    data.close()
                    data_exemplar.close()
                    logging.info('---------- End of Training reached. -----------')
                    return
                step += 1
                sess.close()
                g.finalize()
            data.close()
            data_exemplar.close()
            logging.info('---------- End of Training reached. -----------')
            logging.info('Logdir was: %s' % (log_dir))

def eval_on_data(sess,eval_loss,im_pl,mask_pl,train_pl, dropout_rate_pl,generator):

    num_batches = 0
    loss_tmp = 0
    dice_tmp = 0

    for batch in generator:

        x, y = batch

        feed_dict = {im_pl: x,
                     mask_pl: y,
                     train_pl: False,
                     dropout_rate_pl: 0.0}

        loss_curr, dice_curr = sess.run(eval_loss, feed_dict=feed_dict)

        loss_tmp += loss_curr
        dice_tmp += dice_curr
        num_batches += 1

    avg_loss = loss_tmp / num_batches
    avg_dice = dice_tmp / num_batches
    logging.info('Average loss: %.3f, average dice: %.3f' % (avg_loss, avg_dice))

    return avg_loss, avg_dice

if __name__ == "__main__":
    main(0)