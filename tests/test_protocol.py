import json
from pathlib import Path
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from mantis.architecture import Mantis8M
from experiment_utils import split_training_indices, mantis_embeddings


def test_training_validation_indices_are_disjoint_reproducible_and_complete():
    labels = np.repeat(np.arange(4), 20)
    train, val = split_training_indices(labels)
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(80))
    np.testing.assert_array_equal(train, split_training_indices(labels)[0])
    assert set(labels[train]) == set(labels[val]) == set(range(4))


def test_real_mantis_adapter_receives_gradient_and_changes_after_step():
    torch.manual_seed(0)
    network = get_peft_model(Mantis8M(device='cpu'), LoraConfig(r=2, lora_alpha=4, target_modules=['to_qkv'], bias='none'))
    x = torch.randn(2, 2, 512)
    embedding = mantis_embeddings(network, x)
    assert embedding.shape == (2, 512)
    head = torch.nn.Linear(embedding.shape[1], 2)
    params = {n: p for n, p in network.named_parameters() if p.requires_grad}
    before = {n: p.detach().clone() for n, p in params.items()}
    optimizer = torch.optim.SGD(list(params.values()) + list(head.parameters()), lr=.1)
    torch.nn.functional.cross_entropy(head(embedding), torch.tensor([0, 1])).backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in params.values())
    optimizer.step()
    assert any(not torch.equal(before[n], p) for n, p in params.items())


def test_search_cell_never_reads_test_labels_or_loader():
    notebook = json.loads((Path(__file__).parents[1] / 'notebook_final.ipynb').read_text())
    search = ''.join(notebook['cells'][50]['source'])
    assert 'y_test_int' not in search and 'test_loader' not in search
    assert 'y_val_int' in search and 'val_loader' in search
    lora = ''.join(notebook['cells'][28]['source'])
    assert 'mantis_embeddings(network_lora, x)' in lora
    assert '.transform(' not in lora


def test_calibration_includes_certain_wrong_predictions():
    import ast
    notebook = json.loads((Path(__file__).parents[1] / 'notebook_final.ipynb').read_text())
    tree = ast.parse(''.join(notebook['cells'][15]['source']))
    definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'compute_ece')
    namespace = {}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), '<notebook metrics>', 'exec'), namespace)
    assert namespace['compute_ece'](np.array([[1., 0.], [0., 1.]]), np.array([1, 0])) == 1.
