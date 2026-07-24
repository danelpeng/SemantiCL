import torch
from torchvision import transforms

# Names here are aligned to MTIL benchmark
from .MTIL_datasets.caltech101 import Caltech101
from .MTIL_datasets.cifar100 import CIFAR100
from .MTIL_datasets.dtd import DescribableTextures as DTD
from .MTIL_datasets.eurosat import EuroSAT
from .MTIL_datasets.fgvc_aircraft import FGVCAircraft as Aircraft
from .MTIL_datasets.food101 import Food101 as Food
from .MTIL_datasets.mnist import MNIST
from .MTIL_datasets.oxford_flowers import OxfordFlowers as Flowers
from .MTIL_datasets.oxford_pets import OxfordPets as OxfordPet
from .MTIL_datasets.stanford_cars import StanfordCars
from .MTIL_datasets.sun397 import SUN397
from .MTIL_datasets.ucf101 import UCF101
from .MTIL_datasets.utils import DatasetWrapper

MTIL_TASKS = [
    ("Aircraft", Aircraft),
    ("Caltech101", Caltech101),
    ("CIFAR100", CIFAR100),
    ("DTD", DTD),
    ("EuroSAT", EuroSAT),
    ("Flowers", Flowers),
    ("Food", Food),
    ("MNIST", MNIST),
    ("Oxford_Pet", OxfordPet),
    ("Stanford_Cars", StanfordCars),
    ("SUN397", SUN397),
]

MTIL_ORDER_II_TASKS = [
    ("Stanford_Cars", StanfordCars),
    ("Food", Food),
    ("MNIST", MNIST),
    ("Oxford_Pet", OxfordPet),
    ("Flowers", Flowers),
    ("SUN397", SUN397),
    ("Aircraft", Aircraft),
    ("Caltech101", Caltech101),
    ("DTD", DTD),
    ("EuroSAT", EuroSAT),
    ("CIFAR100", CIFAR100),
]

MTIL_FEWSHOT_TASKS = [
    ("Aircraft", Aircraft),
    ("Caltech101", Caltech101),
    ("CIFAR100", CIFAR100),
    ("DTD", DTD),
    ("Flowers", Flowers),
    ("Food", Food),
    ("Stanford_Cars", StanfordCars),
    ("SUN397", SUN397),
]

XTAIL_TASKS = [
    ("Aircraft", Aircraft),
    ("Caltech101", Caltech101),
    ("DTD", DTD),
    ("EuroSAT", EuroSAT),
    ("Flowers", Flowers),
    ("Food", Food),
    ("MNIST", MNIST),
    ("Oxford_Pet", OxfordPet),
    ("Stanford_Cars", StanfordCars),
    ("SUN397", SUN397),
]


def get_task_specs(cfg):
    """Return ordered ``(dataset_name, dataset_class)`` pairs for a run."""
    if cfg.dataset == "MTIL":
        if cfg.num_shots >= 1:
            task_specs = MTIL_FEWSHOT_TASKS
        elif cfg.MTIL_order_2:
            task_specs = MTIL_ORDER_II_TASKS
        else:
            task_specs = MTIL_TASKS
    elif cfg.dataset == "X-TAIL":
        if cfg.XTAIL_order_2:
            raise NotImplementedError("X-TAIL Order-II is not implemented.")
        task_specs = XTAIL_TASKS
    else:
        raise ValueError(f"Unsupported dataset benchmark: {cfg.dataset!r}")

    if cfg.train_one_dataset >= 0:
        if cfg.train_one_dataset >= len(task_specs):
            raise ValueError(
                f"train_one_dataset={cfg.train_one_dataset} is out of range "
                f"for {len(task_specs)} tasks."
            )
        task_specs = task_specs[cfg.train_one_dataset:cfg.train_one_dataset + 1]

    return list(task_specs)


def get_task_names(cfg):
    return [name for name, _ in get_task_specs(cfg)]


class Lambda(transforms.Lambda):
    def __init__(self, lambd, nb_classes):
        super().__init__(lambd)
        self.nb_classes = nb_classes

    def __call__(self, img):
        return self.lambd(img, self.nb_classes)

def target_transform(x, nb_classes):
    return x + nb_classes

def get_dataset(cfg, split, transforms=None):
    if split == 'val' and (not cfg.use_validation):
        return None, None, None

    is_train = (split == 'train')
    templates = None

    if cfg.dataset == "MTIL":
        '''
            Note that we split dataset to 'train', 'val' and 'test',
            which is different from original MTIL benchmark paper.
        '''
        base_sets = [dataset_class for _, dataset_class in get_task_specs(cfg)]
        dataset = []
        classes_names = []
        templates = []
        for base_set in base_sets:
            base = base_set(cfg.dataset_root, num_shots=cfg.num_shots, seed=cfg.seed)
            classes_names.append(base.classnames)
            templates.append(base.template)
            if split == 'train':
                dataset.append(DatasetWrapper(base.train_x, transform=transforms, is_train=is_train))
            elif split == 'val':
                dataset.append(DatasetWrapper(base.val, transform=transforms, is_train=is_train))
            elif split == 'test':
                dataset.append(DatasetWrapper(base.test, transform=transforms, is_train=is_train))
    elif cfg.dataset == "X-TAIL":
        base_sets = [dataset_class for _, dataset_class in get_task_specs(cfg)]
        dataset = []
        classes_names = []
        templates = []
        nb_classes = 0
        for base_set in base_sets:
            transform_target = Lambda(target_transform, nb_classes)
            base = base_set(cfg.dataset_root, num_shots=cfg.num_shots, seed=cfg.seed)
            classes_names.append(base.classnames)
            templates.append(base.template)
            if split == 'train':
                dataset.append(DatasetWrapper(base.train_x, transform=transforms, target_transform=transform_target,
                                              is_train=is_train))
            elif split == 'val':
                dataset.append(DatasetWrapper(base.val, transform=transforms, target_transform=transform_target,
                                              is_train=is_train))
            elif split == 'test':
                dataset.append(DatasetWrapper(base.test, transform=transforms, target_transform=transform_target,
                                              is_train=is_train))
            nb_classes += len(base.classnames)
    return dataset, classes_names, templates



def parse_sample(sample, is_train, task_id, cfg):
    return sample[0], sample[1], torch.IntTensor([task_id]).repeat(sample[0].size(0))
