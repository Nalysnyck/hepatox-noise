"""Конфігурація: композиція, перевизначення, перевірка.

До переходу на композицію чотири конфігурації були повними копіями одна
одної, а помилка в імені ключа виявлялася як `KeyError` на півгодинному етапі
обчислень. Ці тести закривають обидві вади.
"""
from __future__ import annotations

import copy

import pytest

from hepatox_noise.core import available_profiles, load_config
from hepatox_noise.core.config import _deep_merge, apply_overrides, resolve_config
from hepatox_noise.core.schema import ConfigError, validate_config

PROFILES = ('default', 'smoke', 'convergence')


# ------------------------------------------------------------------ профілі

def test_all_profiles_load_and_validate():
    for name in available_profiles():
        cfg = load_config(name)
        assert cfg['seed'], f'профіль {name}: немає зерна'
        assert cfg.data['base_datasets'], f'профіль {name}: немає базових наборів'


def test_expected_profiles_present():
    assert set(PROFILES) <= set(available_profiles())


def test_profile_resolves_by_name_and_path():
    by_name = resolve_config('smoke')
    assert by_name.name == 'smoke.yaml'
    assert resolve_config(str(by_name)) == by_name


def test_unknown_profile_names_alternatives():
    with pytest.raises(ConfigError) as e:
        load_config('nemaye-takogo')
    assert 'available' in str(e.value)


def test_legacy_path_still_works_with_warning():
    """Старі шляхи лишаються робочими до кінця міграції."""
    with pytest.warns(DeprecationWarning):
        cfg = load_config('configs/smoke2.yaml')
    assert cfg.data['max_n'] == load_config('smoke').data['max_n']


# --------------------------------------------------------------- композиція

def test_profile_inherits_components():
    """Профіль задає відхилення; решта приходить із компонентів."""
    smoke, default = load_config('smoke'), load_config('default')
    # відхилення
    assert smoke.data['max_n'] == 150 and default.data['max_n'] == 1500
    # успадковане без змін
    assert smoke.data['ecfp']['radius'] == default.data['ecfp']['radius']
    assert smoke.meta['alpha_lo'] == default.meta['alpha_lo']
    assert smoke.noise['struct']['in_cluster_rate'] == \
        default.noise['struct']['in_cluster_rate']


def test_lists_are_replaced_not_extended():
    """Інакше профіль із двома рівнями шуму отримав би їх НА ДОДАЧУ до сітки."""
    assert _deep_merge({'a': {'x': [1, 2, 3], 'y': 1}}, {'a': {'x': [9]}}) == \
        {'a': {'x': [9], 'y': 1}}
    assert load_config('smoke').noise['levels'] == [0.05, 0.15, 0.25, 0.35]


def test_nested_dicts_are_merged():
    base = {'ensemble': {'rf': {'n_estimators': 300, 'min_samples_leaf': 2}}}
    over = {'ensemble': {'rf': {'n_estimators': 50}}}
    assert _deep_merge(base, over) == \
        {'ensemble': {'rf': {'n_estimators': 50, 'min_samples_leaf': 2}}}


def test_extends_cycle_is_reported(tmp_path):
    a, b = tmp_path / 'a.yaml', tmp_path / 'b.yaml'
    a.write_text('extends: [b.yaml]\n', encoding='utf-8')
    b.write_text('extends: [a.yaml]\n', encoding='utf-8')
    with pytest.raises(ConfigError, match='circular extends'):
        load_config(str(a))


# ------------------------------------------------------------ перевизначення

def test_overrides_reach_nested_keys():
    cfg = load_config('default', overrides=['data.max_n=500',
                                            'ensemble.rf.n_estimators=10'])
    assert cfg.data['max_n'] == 500
    assert cfg.ensemble['rf']['n_estimators'] == 10


def test_override_keeps_value_type():
    cfg = load_config('default', overrides=['data.stratified_scaffold_folds=true',
                                            'meta.delta=0.5'])
    assert cfg.data['stratified_scaffold_folds'] is True
    assert isinstance(cfg.meta['delta'], float)


def test_malformed_override_is_rejected():
    with pytest.raises(ConfigError):
        apply_overrides({}, ['data.max_n'])


# ------------------------------------------------------------------ перевірка

@pytest.fixture(scope='module')
def base():
    return dict(load_config('default'))


def _broken(base, mutate):
    d = copy.deepcopy(base)
    mutate(d)
    return d


def test_typo_in_key_is_caught_with_suggestion(base):
    d = _broken(base, lambda d: d['data'].__setitem__('n_scaffold_fold', 5))
    with pytest.raises(ConfigError) as e:
        validate_config(d, 'тест')
    assert 'n_scaffold_folds' in str(e.value)


def test_noise_level_out_of_domain_is_caught(base):
    d = _broken(base, lambda d: d['noise'].__setitem__('levels', [0.1, 0.7]))
    with pytest.raises(ConfigError, match='0.5'):
        validate_config(d, 'тест')


def test_unknown_noise_mechanism_is_caught(base):
    d = _broken(base, lambda d: d['noise'].__setitem__('types', ['SYM', 'WEIRD']))
    with pytest.raises(ConfigError, match='WEIRD'):
        validate_config(d, 'тест')


def test_unknown_cluster_mode_is_caught(base):
    d = _broken(base, lambda d: d['noise']['struct'].__setitem__('cluster_mode', 'kmeans'))
    with pytest.raises(ConfigError, match='cluster_mode'):
        validate_config(d, 'тест')


def test_inverted_quantiles_are_caught(base):
    d = _broken(base, lambda d: d['meta'].__setitem__('alpha_lo', 0.99))
    with pytest.raises(ConfigError, match='alpha_hi'):
        validate_config(d, 'тест')


def test_missing_required_key_is_caught(base):
    d = _broken(base, lambda d: d['data'].pop('ecfp'))
    with pytest.raises(ConfigError, match='ecfp'):
        validate_config(d, 'тест')


def test_validation_does_not_mutate(base):
    """Замовчування живуть у коді, не в схемі (core/schema.py, докстрок).

    Якби перевірка підставляла свої значення, профіль без
    `ensemble.chemberta.unfreeze_last` отримав би 4 замість нуля, який
    використовує код, — і поведінка моделі змінилася б мовчки.
    """
    before = copy.deepcopy(base)
    after = validate_config(base, 'тест')
    assert after == before
    assert after is base
