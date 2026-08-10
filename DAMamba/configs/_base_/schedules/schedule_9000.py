# optimizer
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
optimizer_config = dict()
# learning policy
lr_config = dict(policy='poly', power=0.9, min_lr=1e-4, by_epoch=False)
# runtime settings
# 9000 iterations = 100 epochs (900 training images / 8 batch_size ≈ 112.5 iters/epoch,
# but with a split of ~720 images gives exactly 90 iters/epoch -> 100 epochs = 9000)
runner = dict(type='IterBasedRunner', max_iters=9000)
checkpoint_config = dict(by_epoch=False, interval=900)   # save every 10 epochs
evaluation = dict(interval=900, metric='mIoU')           # evaluate every 10 epochs