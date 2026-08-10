# optimizer
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
optimizer_config = dict()
# learning policy
lr_config = dict(policy='poly', power=0.9, min_lr=1e-4, by_epoch=False)
# runtime settings
# 25000 iterations = 100 epochs (2000 images / 8 batch_size = 250 iters/epoch)
runner = dict(type='IterBasedRunner', max_iters=25000)
checkpoint_config = dict(by_epoch=False, interval=2500)  # Save every 10 epochs
evaluation = dict(interval=2500, metric='mIoU')  # Evaluate every 10 epochs