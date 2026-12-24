import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------------------
# UTILITIES
# ------------------------------------------------------------------------------

# bypassed by SynFlow
NORM_LAYERS = (nn.modules.batchnorm._BatchNorm,
               nn.modules.instancenorm._InstanceNorm,
               nn.GroupNorm,
               nn.LayerNorm)


def _weighted_layers(model):
    """
    Gets the convolutional and linear layers, as these are the only ones the
    proxies account for (i.e. normalization layers and biases are left out)
    """
    return [module for module in model.modules() \
            if isinstance(module, (nn.Conv2d, nn.Linear))]


def _backpropagate_loss(model, inputs, labels):
    model.train()
    model.zero_grad()
    F.cross_entropy(model(inputs), labels).backward()


# ------------------------------------------------------------------------------
# BASELINES
# ------------------------------------------------------------------------------


def total_params_proxy(model, inputs, labels):
    """
    The number of parameters in the model.

    Not much of a proxy, but a surprisingly strong baseline that the rest
    should be compared against; a proxy that cannot beat it is most likely just
    measuring the model's size.
    """
    return model.total_params


def mflops_proxy(model, inputs, labels):
    """
    The model's MFLOPs per forward pass (see :func:`~total_params_proxy`)
    """
    return model.flops / 1e6


# ------------------------------------------------------------------------------
# GRADIENT-BASED PROXIES
# ------------------------------------------------------------------------------


def grad_norm_proxy(model, inputs, labels):
    """
    The sum of the layers' gradient norms after a single backward pass.

    Abdelfattah et al., "Zero-Cost Proxies for Lightweight NAS" (ICLR 2021)
    """
    _backpropagate_loss(model, inputs, labels)

    return sum(layer.weight.grad.norm().item() \
               for layer in _weighted_layers(model))


def snip_proxy(model, inputs, labels):
    """
    Connection sensitivity; approximates how much the loss would change if each
    of the weights were to be removed.

    Lee et al., "SNIP: Single-shot Network Pruning based on Connection
    Sensitivity" (ICLR 2019)
    """
    _backpropagate_loss(model, inputs, labels)

    return sum((layer.weight * layer.weight.grad).abs().sum().item() \
               for layer in _weighted_layers(model))


def synflow_proxy(model, inputs, labels):
    """
    Synaptic flow; the sum of the products of the absolute weights along the
    paths of the network. This does not depend on the data, only on its shape.

    Tanaka et al., "Pruning neural networks without any data by iteratively
    conserving synaptic flow" (NeurIPS 2020)
    """
    # the products blow up quite quickly in deeper networks, hence the double
    # precision (not supported by MPS)
    dtype = torch.float32 if inputs.device.type == 'mps' else torch.float64
    model.to(dtype)
    model.eval()

    with torch.no_grad():
        for param in model.parameters():
            param.abs_()

    # normalizing the activations would cancel out the weights' magnitudes;
    # returning a value from a forward hook overrides the layer's output
    for module in model.modules():
        if isinstance(module, NORM_LAYERS):
            module.register_forward_hook(lambda module, args, out: args[0])

    model.zero_grad()
    ones = torch.ones((1, *inputs.shape[1:]), dtype=dtype,
                      device=inputs.device)
    model(ones).sum().backward()

    return sum((layer.weight * layer.weight.grad).abs().sum().item() \
               for layer in _weighted_layers(model))


# keys that the scores are recorded under; these match the ones in `ICObjective`
ZERO_COST_PROXIES = {
    'total_params': total_params_proxy,
    'mflops': mflops_proxy,
    'grad_norm': grad_norm_proxy,
    'snip': snip_proxy,
    'synflow': synflow_proxy
}
