import logging
import os

def logging_save(save_path, type):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if type == 'train':
        file_handler = logging.FileHandler(os.path.join(save_path, 'log.txt'))
    elif type == 'test':
        file_handler = logging.FileHandler(os.path.join(save_path, 'log_result.txt'))
    else:
        raise ValueError("Invalid value for 'type'. 'type' must be either 'train' or 'test'.")
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
