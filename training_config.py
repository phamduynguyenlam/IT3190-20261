"""Dataset-specific transforms and batch sizes."""
from torchvision import transforms


def dataset_args(data, aug, workers):
    settings = {
        'MNIST': ((0.1307,), (0.3081,), 64),
        'FashionMNIST': ((0.1307,), (0.3081,), 64),
        'CIFAR10': ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 128),
        'SVHN': ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970), 64),
    }
    mean, std, batch_size = settings[data]
    evaluation = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    training = evaluation
    if data == 'CIFAR10' and aug:
        training = transforms.Compose([transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
    return dict(transform=training, transformTest=evaluation,
                loader_tr_args=dict(batch_size=batch_size, num_workers=workers),
                loader_te_args=dict(batch_size=1000, num_workers=workers))
