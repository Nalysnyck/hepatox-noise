"""Чотири паралельних молекулярних представлення (п. 2.1.4).

1) ECFP4 (2048 біт)            -> Random Forest, XGBoost, kNN(Танімото)
2) фізико-хімічні дескриптори   -> доповнення до фінгерпринтів
3) молекулярний граф            -> D-MPNN
4) токенізований SMILES         -> хімічний трансформер (ChemBERTa)

Представлення не залежать від міток, тому обчислюються один раз на базовий набір
і кешуються в data/artifacts/features/<dataset>.npz (п. 2.4.1 — матеріалізація артефактів).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')

# ---------------------------------------------------------------- ECFP4


def ecfp_generator(radius: int = 2, n_bits: int = 2048):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def ecfp_matrix(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    gen = ecfp_generator(radius, n_bits)
    X = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        fp = gen.GetFingerprint(m)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        X[i] = arr
    return X


def ecfp_bitvects(smiles: list[str], radius: int = 2, n_bits: int = 2048):
    """RDKit ExplicitBitVect — потрібні для швидкого BulkTanimotoSimilarity."""
    gen = ecfp_generator(radius, n_bits)
    out = []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        out.append(gen.GetFingerprint(m) if m is not None else gen.GetFingerprint(Chem.MolFromSmiles('C')))
    return out


# ------------------------------------------------- фізико-хімічні дескриптори

_DESC = dict(Descriptors.descList)


def descriptor_matrix(smiles: list[str], names: list[str]) -> np.ndarray:
    fns = [(n, _DESC[n]) for n in names if n in _DESC]
    X = np.zeros((len(smiles), len(fns)), dtype=np.float32)
    for i, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for j, (_, fn) in enumerate(fns):
            try:
                v = fn(m)
            except Exception:
                v = 0.0
            X[i, j] = 0.0 if v is None or not np.isfinite(v) else float(v)
    return X


def descriptor_names(names: list[str]) -> list[str]:
    return [n for n in names if n in _DESC]


# ------------------------------------------------------- молекулярний граф

ATOM_SYMBOLS = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'B', 'Si', 'Se', 'other']
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

ATOM_FDIM = len(ATOM_SYMBOLS) + 6 + 5 + len(HYBRIDIZATIONS) + 1 + 1 + 1  # 13+6+5+5+3 = 32
BOND_FDIM = len(BOND_TYPES) + 2  # тип + кільце + сполученість


def _onehot(value, choices) -> list[float]:
    v = [0.0] * len(choices)
    try:
        v[choices.index(value)] = 1.0
    except ValueError:
        pass
    return v


def atom_features(a: Chem.Atom) -> list[float]:
    sym = a.GetSymbol() if a.GetSymbol() in ATOM_SYMBOLS else 'other'
    return (
        _onehot(sym, ATOM_SYMBOLS)
        + _onehot(min(a.GetDegree(), 5), [0, 1, 2, 3, 4, 5])
        + _onehot(max(min(a.GetFormalCharge(), 2), -2), [-2, -1, 0, 1, 2])
        + _onehot(a.GetHybridization(), HYBRIDIZATIONS)
        + [1.0 if a.GetIsAromatic() else 0.0,
           a.GetTotalNumHs() / 4.0,
           a.GetMass() / 100.0]
    )


def bond_features(b: Chem.Bond) -> list[float]:
    return _onehot(b.GetBondType(), BOND_TYPES) + [
        1.0 if b.IsInRing() else 0.0,
        1.0 if b.GetIsConjugated() else 0.0,
    ]


class MolGraph:
    """Спрямований граф у представленні, придатному для D-MPNN.

    f_atoms: (n_atoms, ATOM_FDIM); f_bonds: (n_dir_bonds, BOND_FDIM);
    a2b: для кожного атома — індекси вхідних спрямованих зв'язків;
    b2a: початковий атом спрямованого зв'язку; b2rev: обернений зв'язок.
    """

    __slots__ = ('f_atoms', 'f_bonds', 'a2b', 'b2a', 'b2rev', 'n_atoms', 'n_bonds')

    def __init__(self, smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            mol = Chem.MolFromSmiles('C')
        self.f_atoms = [atom_features(a) for a in mol.GetAtoms()]
        self.n_atoms = len(self.f_atoms)
        self.f_bonds: list[list[float]] = []
        self.a2b: list[list[int]] = [[] for _ in range(self.n_atoms)]
        self.b2a: list[int] = []
        self.b2rev: list[int] = []
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bf = bond_features(b)
            # u -> v
            i1 = len(self.f_bonds)
            self.f_bonds.append(self.f_atoms[u] + bf)
            self.a2b[v].append(i1)
            self.b2a.append(u)
            # v -> u
            i2 = len(self.f_bonds)
            self.f_bonds.append(self.f_atoms[v] + bf)
            self.a2b[u].append(i2)
            self.b2a.append(v)
            self.b2rev.extend([i2, i1])
        self.n_bonds = len(self.f_bonds)


def mol_graphs(smiles: list[str]) -> list[MolGraph]:
    return [MolGraph(s) for s in smiles]


# ------------------------------------------------- токенізований SMILES / ChemBERTa


def chemberta_embeddings(smiles: list[str], model_name: str, max_len: int = 256,
                         batch_size: int = 64) -> np.ndarray:
    """Вектори [CLS] попередньо навченого хімічного трансформера.

    Трансформер використовується як заморожений кодувальник: ембедінги не залежать
    від міток, тому обчислюються один раз на набір, а на кожній зашумленій копії
    донавчається лише легка класифікаційна голова (див. ensemble/chemberta.py).
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(smiles), batch_size):
            batch = smiles[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
            h = model(**enc).last_hidden_state            # (B, L, H)
            mask = enc['attention_mask'].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)   # mean-pooling
            outs.append(pooled.numpy().astype(np.float32))
    return np.vstack(outs)


def smiles_token_ids(smiles: list[str], model_name: str, max_len: int = 256) -> np.ndarray:
    """Токенізований канонічний SMILES (четверте представлення, п. 2.1.4)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    enc = tok(smiles, padding='max_length', truncation=True, max_length=max_len)
    return np.asarray(enc['input_ids'], dtype=np.int32)


# ------------------------------------------------------------------ кеш


def features_path(feature_layer: Path, dataset: str, tag: str = '') -> Path:
    """Шлях до представлень набору у шарі 04_feature (ADR-0001)."""
    feature_layer.mkdir(parents=True, exist_ok=True)
    return feature_layer / f'{dataset}{tag}.npz'
