# Copyright (C) Firat Ozdemir, ETH Zurich, 2019.
#Author: Firat Ozdemir, ETH Zurich, 2019, fozdemir@gmail.com

import tensorflow as tf
import numpy as np


def weighted_cross_entropy_loss(logits, labels, class_weights, nlabels, **kwargs):

    convertlabels2onehot = kwargs.get('convertlabels2onehot', True)

    n_class = len(class_weights)

    if convertlabels2onehot:
        labels = tf.one_hot(labels, depth=nlabels)

    flat_logits = tf.reshape(logits, [-1, n_class])
    flat_labels = tf.reshape(labels, [-1, n_class])

    loss_voxels = tf.nn.softmax_cross_entropy_with_logits_v2(logits=flat_logits, labels=flat_labels)

    if not np.all(class_weights == class_weights[0]):
        class_weights_t = tf.constant(np.array(class_weights, dtype=np.float32))
        w_t = tf.math.reduce_sum(tf.math.multiply(flat_labels, class_weights_t), axis=-1) #weight for every voxel.
        loss_voxels = tf.math.multiply(loss_voxels, w_t)
    else:
        print('All classes have same weight, non-weighted loss is going to be applied.')

    scalar_loss = tf.math.reduce_mean(loss_voxels)
    return scalar_loss

def weighted_soft_dice_class_array(logits, labels, nlabels, epsilon=1.e-8):
    '''Function expects logits and labels in a "categorical" form (one-hot encoded, also supports if classes are
        not mutually exclusive)'''

    flat_logits = tf.reshape(logits, [-1, nlabels])
    flat_logits = tf.nn.softmax(flat_logits, axis=1)
    flat_labels = tf.reshape(labels, [-1, nlabels])

    intersection = tf.math.reduce_sum(tf.math.multiply(flat_logits, flat_labels), axis=0) # |X \cap Y| per class
    x = tf.math.reduce_sum(flat_logits, axis=0) #|X|
    y = tf.math.reduce_sum(flat_labels, axis=0) #|Y|

    dice_array = 2 * intersection / (x + y + epsilon)
    return dice_array

def optimizer_step(loss, learning_rate, **kwargs):
    '''Optimizer for this training is fixed to "Adam Optimizer"'''
    optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)

    var_list = kwargs.get('var_list', tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES))
    update_ops = kwargs.get('update_ops', tf.get_collection(tf.GraphKeys.UPDATE_OPS))
    with tf.control_dependencies(update_ops):
        train_op = optimizer.minimize(loss, var_list=[var_list])
    return train_op

def evaluate(logits,labels, nlabels,class_weights, **kwargs):
    convertlabels2onehot = kwargs.get('convertlabels2onehot', True)
    loss_segmentation = weighted_cross_entropy_loss(logits=logits, labels=labels, nlabels=nlabels, class_weights=class_weights)
    if convertlabels2onehot:
        dice_array = weighted_soft_dice_class_array(logits=logits, labels=tf.one_hot(labels, depth=nlabels), nlabels=nlabels)
    else:
        dice_array = weighted_soft_dice_class_array(logits=logits, labels=labels, nlabels=nlabels)

    dice_array_foreground = dice_array[...,1:] #ignoring first label from evaluation as it is typically "background"
    return loss_segmentation, tf.math.reduce_mean(dice_array_foreground)