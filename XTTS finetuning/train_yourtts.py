import os
import torch
import argparse
import logging
from trainer.trainer import Trainer, TrainerArgs
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits, VitsArgs, VitsAudioConfig
from TTS.tts.configs.shared_configs import BaseDatasetConfig, CharactersConfig
from TTS.utils.audio import AudioProcessor

# Set up logging
logging.basicConfig(
    filename="/content/drive/MyDrive/finetuning.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger()

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Fine-tune XTTS model")
parser.add_argument("--config_path", type=str, required=True, help="Path to config file")
parser.add_argument("--restore_path", type=str, default=None, help="Path to model checkpoint to restore")
args = parser.parse_args()

# Global CONFIG
CONFIG = {
    "DATASET_PATH": "/content/drive/MyDrive/dataset/",
    "OUTPUT_PATH": "/content/drive/MyDrive/finetuned_xtts/",
    "CHECKPOINT_DIR": "/content/drive/MyDrive/xtts_model/",
    "CONFIG_PATH": args.config_path,
    "BATCH_SIZE": 2,
    "SAMPLE_RATE": 16000,
    "LANG": "ar"
}

# Audio Configuration (reverted to match VITS model expectations)
audio_config = VitsAudioConfig(
    sample_rate=16000,
    hop_length=256,
    win_length=1024,
    fft_size=1024,
    mel_fmin=0.0,
    mel_fmax=None,
    num_mels=80,
)

# Model Architecture Configuration
model_args = VitsArgs(
    spec_segment_size=62,
    hidden_channels=192,
    hidden_channels_ffn_text_encoder=768,
    num_heads_text_encoder=2,
    num_layers_text_encoder=10,
    kernel_size_text_encoder=3,
    dropout_p_text_encoder=0.1,
    d_vector_file=None,
    use_d_vector_file=False,  # Disabled pre-trained speaker encoder
    d_vector_dim=512,
    use_language_embedding=True,
    embedded_language_dim=4,
    num_languages=1,
    speaker_encoder_model_path=None,  # Not used since use_d_vector_file=False
    speaker_encoder_config_path=None,
)

# Dataset Configuration
scc22_config = BaseDatasetConfig(
    formatter="ljspeech",
    dataset_name="scc22",
    meta_file_train="train_metadata.csv",
    meta_file_val="eval_metadata.csv",
    path="/content/drive/MyDrive/dataset/",
    language="ar",
)
DATASETS_CONFIG_LIST = [scc22_config]
characters_config = CharactersConfig(
    characters_class="TTS.tts.models.vits.VitsCharacters",
    pad="_",
    eos="&",
    bos="*",
    blank=None,
    characters="ءآأإئابتثجحخدذرزسشصضطظعغفقكلمنهويةى",
    punctuations="!'(),-.:;؟ ",
    phonemes=None,
    is_unique=True,
    is_sorted=True,
)

# Main Model Configuration
config = VitsConfig(
    output_path=CONFIG["OUTPUT_PATH"],
    model_args=model_args,
    run_name="XTTS-SCC22",
    project_name="XTTS",
    run_description="XTTS fine-tuned on Arabic samples",
    dashboard_logger="tensorboard",
    logger_uri=None,
    audio=audio_config,
    batch_size=CONFIG["BATCH_SIZE"],
    batch_group_size=2,
    eval_batch_size=1,
    num_loader_workers=2,
    eval_split_max_size=1,
    print_step=10,
    plot_step=50,
    log_model_step=50,
    save_step=100,
    save_n_checkpoints=2,
    save_checkpoints=True,
    target_loss="loss_1",
    print_eval=False,
    use_phonemes=False,
    phonemizer="espeak",
    phoneme_language="ar",
    compute_input_seq_cache=True,
    add_blank=True,
    text_cleaner="multilingual_cleaners",
    characters=characters_config,
    phoneme_cache_path=None,
    precompute_num_workers=2,
    start_by_longest=True,
    datasets=DATASETS_CONFIG_LIST,
    cudnn_benchmark=False,
    max_audio_len=CONFIG["SAMPLE_RATE"] * 25,
    mixed_precision=False,
    test_sentences=[
        ["مرحبا هذا نموذج تعليمي", "Speaker_1", None, "ar"],
        ["اليوم هو يوم مشمس", "Speaker_2", None, "ar"],
    ],
    use_weighted_sampler=False,
    speaker_encoder_loss_alpha=10.0,
)

# Save config to file
logger.info("Saving config to %s", CONFIG["CONFIG_PATH"])
with open(CONFIG["CONFIG_PATH"], "w") as f:
    f.write(config.to_json())
logger.info("Config saved successfully")

# Initialize audio processor for main model
ap = AudioProcessor(**config.audio.to_dict())
logger.info("Audio processor initialized with config: %s", config.audio.to_dict())

# Check for speakers.pth as a potential speaker encoder checkpoint
potential_speaker_checkpoint = "/content/drive/MyDrive/dataset/speakers.pth"
if os.path.exists(potential_speaker_checkpoint):
    logger.info(f"Inspecting potential speaker encoder checkpoint: {potential_speaker_checkpoint}")
    checkpoint = torch.load(potential_speaker_checkpoint, map_location="cpu")
    if isinstance(checkpoint, dict):
        logger.info(f"Checkpoint keys: {list(checkpoint.keys())}")
        if 'model' in checkpoint:
            logger.info(f"First 20 model keys: {list(checkpoint['model'].keys())[:20]}")
        else:
            logger.info(f"First 20 checkpoint keys (no 'model' key): {list(checkpoint.keys())[:20]}")
else:
    logger.info(f"Potential speaker encoder checkpoint not found: {potential_speaker_checkpoint}")

# Initialize model
try:
    model = Vits.init_from_config(config)
    logger.info("Model initialized with config")
except Exception as e:
    logger.error(f"Failed to initialize model: {str(e)}")
    raise

# Load checkpoint if restore_path is provided
if args.restore_path:
    checkpoint_path = "/content/drive/MyDrive/xtts_model/speakers_xtts.pth"
    logger.info(f"Checking checkpoint path: {checkpoint_path}")
    if os.path.exists(checkpoint_path):
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        # Log checkpoint keys for debugging
        checkpoint_keys = list(checkpoint['model'].keys())[:20] if 'model' in checkpoint else list(checkpoint.keys())[:20]
        logger.info(f"First 20 checkpoint keys: {checkpoint_keys}")
        
        # Load model state dict, handling missing keys
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in (checkpoint['model'].items() if 'model' in checkpoint else checkpoint.items()) if k in model_dict}
        missing_keys = [k for k in model_dict.keys() if k not in pretrained_dict]
        logger.info(f"Missing keys in checkpoint: {missing_keys}")
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)
        logger.info("Checkpoint loaded successfully with missing layers handled")
    else:
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
else:
    logger.info("No --restore_path provided, initializing model from scratch")

# Set audio processor for the model
model.ap = ap

# Load dataset
try:
    from TTS.tts.datasets import load_tts_samples
    train_samples, eval_samples = load_tts_samples(DATASETS_CONFIG_LIST, eval_split=True)
    logger.info("Dataset loaded successfully")
    logger.info("First training sample: %s", train_samples[0] if train_samples else "No samples")
except Exception as e:
    logger.error(f"Failed to load dataset: {str(e)}")
    raise

# Initialize trainer
trainer_args = TrainerArgs(
    restore_path=args.restore_path,
    skip_train_epoch=False,
    use_ddp=False,
)
logger.info("Initializing Trainer")
trainer = Trainer(
    trainer_args,
    config,
    CONFIG["OUTPUT_PATH"],
    model=model,
    train_samples=train_samples,
    eval_samples=eval_samples,
)

# Start training
logger.info("Starting fine-tuning")
try:
    trainer.fit()
except Exception as e:
    logger.error(f"Fine-tuning failed: {str(e)}")
    raise