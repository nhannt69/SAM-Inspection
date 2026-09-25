import segmentation_models_pytorch as smp


def build_model(encoder_weights="imagenet"):
    """U-Net with a ResNet50 encoder and scSE decoder attention."""
    return smp.Unet(
        encoder_name="resnet50",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation="sigmoid",
        decoder_attention_type="scse",
        decoder_use_batchnorm=True,
        decoder_dropout=0.2,
    )
