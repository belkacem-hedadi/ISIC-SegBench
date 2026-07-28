from diffusers import AutoencoderTiny as AT

from SegDT.registery import MODELS

@MODELS.register_module("AutoencoderTiny")

def AutoencoderTiny(**kwargs):
    return AT.from_pretrained(**kwargs)

