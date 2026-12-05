import argparse
import os

from config import cfg
from data.datasets.make_dataloader_text import make_dataloader
from engine.processor import do_inference
from modeling import make_model
from utils.logger import setup_logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LAMP Testing")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )
    parser.add_argument(
        "--weight", default="", help="path to the trained checkpoint", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    if args.config_file:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    output_dir = cfg.OUTPUT_DIR
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    logger = setup_logger("LAMP", output_dir, if_train=False)
    logger.info(args)

    if args.config_file:
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r', encoding='utf-8') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    checkpoint = args.weight or cfg.TEST.WEIGHT
    if not checkpoint:
        raise ValueError("Set --weight or TEST.WEIGHT to a trained checkpoint.")
    checkpoint = os.path.abspath(os.path.expanduser(checkpoint))
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint))

    _, _, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    logger.info("Loading checkpoint from %s", checkpoint)
    model.load_param(checkpoint)
    model.eval()
    do_inference(cfg, model, val_loader, num_query, return_pattern=3)
