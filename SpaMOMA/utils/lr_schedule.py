"""Piecewise non-increasing LR floors and exact used-prefix resume checks.

This module is pure Python: resolving or auditing a schedule consumes no RNG.
The floor is expressed in decoder/base LR units; all groups share a multiplier.
"""
import hashlib
import math
import struct


def normalize_lr_floor_schedule(schedule, nominal_floor):
    if schedule is None:
        return None
    if (isinstance(nominal_floor, bool) or not isinstance(nominal_floor, (int, float))
            or not math.isfinite(nominal_floor) or nominal_floor <= 0):
        raise ValueError('Nominal LR floor must be finite and positive')
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError('lr_floor_schedule must be a nonempty list of [step, floor]')
    normalized = []
    previous_step, previous_floor = -1, float(nominal_floor)
    for pair in schedule:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('Each LR floor entry must contain [step, floor]')
        step, floor = pair
        if isinstance(step, bool) or not isinstance(step, int) or step < 0 or step <= previous_step:
            raise ValueError('LR floor steps must be nonnegative strictly increasing integers')
        if (isinstance(floor, bool) or not isinstance(floor, (int, float))
                or not math.isfinite(floor) or floor < 0 or floor > previous_floor):
            raise ValueError('LR floors must be finite, nonnegative, and non-increasing from the nominal floor')
        normalized.append([step, float(floor)])
        previous_step, previous_floor = step, float(floor)
    if normalized[0][0] != 0:
        raise ValueError('LR floor schedule must start at step0')
    return normalized


def lr_multiplier(step, base_lr, nominal_floor, decay_steps, decay_gamma, schedule=None):
    floor = nominal_floor
    if schedule is not None:
        for boundary, value in schedule:
            if boundary > step:
                break
            floor = value
    return max(floor / base_lr, decay_gamma ** (step // decay_steps))


def _groups(config):
    groups = config.get('optimizer_groups')
    if groups is not None:
        return [(group['name'], group['initial_lr']) for group in groups]
    return [('legacy', config['learning_rate'])]


def prove_lr_prefix(previous_config, new_config, global_step):
    """Compare every group's effective LR actually used at steps[0,G)."""
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError('global_step must be a nonnegative integer')
    keys = ('learning_rate', 'cnn_lr', 'decoder_lr', 'min_learning_rate',
            'lr_decay_steps', 'lr_decay_gamma', 'optimizer_groups', 'min_cnn_learning_rate')
    changed = [key for key in keys if previous_config.get(key) != new_config.get(key)]
    if changed:
        raise ValueError('Resume LR/parameter-group configuration differs: ' + ', '.join(changed))
    nominal = new_config['min_learning_rate']
    old_schedule = normalize_lr_floor_schedule(previous_config.get('lr_floor_schedule'), nominal)
    new_schedule = normalize_lr_floor_schedule(new_config.get('lr_floor_schedule'), nominal)
    groups = _groups(new_config)
    base = new_config.get('decoder_lr') or new_config['learning_rate']
    decay, gamma = new_config['lr_decay_steps'], new_config['lr_decay_gamma']
    old_hashes, new_hashes = [], []
    for name, initial_lr in groups:
        old_digest, new_digest = hashlib.sha256(), hashlib.sha256()
        for step in range(global_step):
            old = initial_lr * lr_multiplier(step, base, nominal, decay, gamma, old_schedule)
            new = initial_lr * lr_multiplier(step, base, nominal, decay, gamma, new_schedule)
            old_bytes, new_bytes = struct.pack('!d', old), struct.pack('!d', new)
            if old_bytes != new_bytes:
                raise ValueError(f'Resume changes already used LR at optimizer step{step}, group{name}: {old!r} -> {new!r}')
            old_digest.update(old_bytes)
            new_digest.update(new_bytes)
        old_hashes.append(dict(name=name, sha256=old_digest.hexdigest()))
        new_hashes.append(dict(name=name, sha256=new_digest.hexdigest()))
    return dict(used_step_interval=[0, global_step], interval_end_exclusive=True,
                checked_steps_per_group=global_step, every_used_group_rate_bitwise_equal=True,
                previous_schedule=old_schedule, new_schedule=new_schedule,
                old_prefix_hashes=old_hashes, new_prefix_hashes=new_hashes)


def refresh_current_lr(optimizer, scheduler, previous_config, new_config, global_step):
    """After loading state, replace only unused current LR at lambda(G).

    Optimizer moments/steps, scheduler step counters, base_lrs and RNG are untouched.
    LambdaLR stores None for plain lambda callables; loading its state keeps the
    newly constructed lr_lambdas, which must implement the requested new schedule.
    """
    proof = prove_lr_prefix(previous_config, new_config, global_step)
    if scheduler.last_epoch != global_step:
        raise ValueError('Resume scheduler.last_epoch differs from global_step')
    groups = _groups(new_config)
    initial_lrs = [value for _, value in groups]
    if list(scheduler.base_lrs) != initial_lrs or len(optimizer.param_groups) != len(groups):
        raise ValueError('Resume scheduler base_lrs/optimizer group count differs')
    if len(scheduler._last_lr) != len(groups):
        raise ValueError('Resume scheduler current LR group count differs')
    base = new_config.get('decoder_lr') or new_config['learning_rate']
    nominal, decay, gamma = (new_config[k] for k in ('min_learning_rate', 'lr_decay_steps', 'lr_decay_gamma'))
    before, after = [], []
    for index, ((name, initial_lr), group) in enumerate(zip(groups, optimizer.param_groups)):
        if group.get('initial_lr') != initial_lr:
            raise ValueError('Resume optimizer initial_lr differs')
        if name != 'legacy' and group.get('name') != name:
            raise ValueError('Resume optimizer group order/name differs')
        expected_old = initial_lr * lr_multiplier(global_step, base, nominal, decay, gamma, proof['previous_schedule'])
        expected_new = initial_lr * lr_multiplier(global_step, base, nominal, decay, gamma, proof['new_schedule'])
        if group['lr'] != expected_old or scheduler._last_lr[index] != expected_old:
            raise ValueError('Saved optimizer/scheduler current LR disagrees with its saved schedule')
        if scheduler.lr_lambdas[index](global_step) * initial_lr != expected_new:
            raise ValueError('Loaded LambdaLR callable does not implement the requested new schedule')
        before.append(group['lr'])
        after.append(expected_new)
    for group, rate in zip(optimizer.param_groups, after):
        group['lr'] = rate
    scheduler._last_lr = list(after)
    proof.update(last_epoch_before=global_step, last_epoch_after=scheduler.last_epoch,
                 scheduler_step_count=scheduler._step_count, optimizer_current_lrs_before=before,
                 optimizer_current_lrs_after=after, group_names=[name for name, _ in groups],
                 no_optimizer_or_scheduler_step=True, only_unused_next_step_current_rates_changed=True)
    return proof
