from yacs.config import CfgNode as CN


def get_default_cfg():
    cfg = CN()
    cfg.dataset_root = "datasets/MTIL"
    cfg.description_dir = "code/descriptions/gpt-4o/v2"
    cfg.output_dir = "experiments"
    cfg.model_backbone_name = "ViT-B/16"
    cfg.input_size = (224, 224)
    cfg.scenario = "domain-task"
    cfg.dataset = "MTIL"
    cfg.num_shots = -1
    cfg.seed = 42
    cfg.use_validation = True
    cfg.load_file = ""
    cfg.eval_only = False
    cfg.num_workers = 8
    cfg.train_one_dataset = -1
    cfg.MTIL_order_2 = False
    cfg.XTAIL_order_2 = False

    cfg.SEMANTICL = CN()
    cfg.SEMANTICL.adapter_bottleneck = 64
    cfg.SEMANTICL.adapter_scalar = 0.1
    cfg.SEMANTICL.top_k = 5
    cfg.SEMANTICL.alignment_weight = 0.1
    cfg.SEMANTICL.batchwise_routing = True
    cfg.SEMANTICL.text_chunk_size = 128

    cfg.SEMANTICL.optim = CN()
    cfg.SEMANTICL.optim.batch_size = 128
    cfg.SEMANTICL.optim.name = "SGD"
    cfg.SEMANTICL.optim.lr = 0.1
    cfg.SEMANTICL.optim.max_epoch = 10
    cfg.SEMANTICL.optim.weight_decay = 0.0
    cfg.SEMANTICL.optim.lr_scheduler = "cosine"
    cfg.SEMANTICL.optim.warmup_epoch = 0
    return cfg


def setup_cfg(args):
    cfg = get_default_cfg()
    cfg.merge_from_file(args.config_path)
    cfg.gpu_id = args.gpu_id
    cfg.debug_flag = args.debug
    cfg.config_path = args.config_path
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg
