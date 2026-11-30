"""Run one Swerve action update or reproduce a released benchmark protocol."""
import argparse
from copy import deepcopy
import importlib
import os
from pathlib import Path
import sys

from .native import assets, common

METHODS = ['full_rollback', 'wait', 'swap', 'partial_rollback', 'renoising', 'swerve']
ABLATION_METHODS = ['full_rollback', 'swap', 'rewrite_only', 'rewrite_reallocate', 'swerve']
TEMPORAL_METHODS = ['full_prefix_clamped', 'wait', 'swap', 'partial_rollback', 'renoising', 'swerve']


def configure(out, backbone, groups):
    common.OUT = out
    common.FPS = 24 if backbone == 'hy' else 16
    common.METHODS = list(dict.fromkeys(method for group in groups for method in group['methods']))
    common.TOTAL = sum(len(g['methods']) * len(g['event_pose_indices']) for g in groups)


def require_assets(backbone):
    if sys.platform != 'linux':
        raise SystemExit('Native model inference requires Linux/CUDA.')
    if backbone == 'minwm':
        paths = [assets.MINWM_SOURCE/'Wan21/configs/causal_forcing_dmd_camera.yaml', assets.MINWM_CHECKPOINT]
    else:
        paths = [assets.HY_SOURCE/'hyvideo', assets.HY_BASE, assets.HY_ACTION]
        if 'RANK' not in os.environ:
            raise SystemExit('Launch HY with python -m torch.distributed.run --standalone --nproc_per_node=1 -m swerve.run …')
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit('Missing model or source files:\n' + '\n'.join(missing))


def group_image(group):
    image = group.get('reference_image')
    if image is not None:
        group['reference_image'] = str((assets.ROOT/image).resolve())
    if 'pilot_spec' in group:
        group['pilot_spec']['reference_image'] = group['reference_image']


def choose_groups(args):
    if args.protocol == 'development':
        image = args.image.resolve() if args.image else None
        group = common.development_group(args.old, args.new, args.seed, args.prompt, image)
        group['methods'] = ['full_rollback', 'swerve'] if args.with_full else ['swerve']
        return [group]
    name = 'hy_temporal' if args.protocol == 'temporal' else f'{args.backbone}_whole_{args.protocol}'
    if args.protocol in {'ablation', 'expanded'}:
        name = f'{args.backbone}_whole_seen'
    groups = deepcopy(common.read(assets.INPUTS/'protocols'/f'{name}.json')['groups'])
    if args.protocol == 'expanded':
        extension = common.read(assets.INPUTS/'protocols'/f'{args.backbone}_whole_extension.json')['groups']
        groups.extend(extension)
    default = TEMPORAL_METHODS if args.protocol == 'temporal' else ABLATION_METHODS if args.protocol == 'ablation' else METHODS
    if args.methods and not set(args.methods) <= set(default):
        raise SystemExit(f'Methods supported for this protocol: {", ".join(default)}')
    for group in groups:
        group_image(group)
        group['methods'] = [m for m in group.get('methods', default) if m in (args.methods or default)]
        if args.backbone == 'minwm' or args.protocol != 'temporal':
            group['methods'] = list(args.methods or default)
    return [g for g in groups if g['methods']]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('backbone', choices=['minwm', 'hy'])
    p.add_argument('--protocol', choices=['development', 'seen', 'unseen', 'extension', 'expanded', 'temporal', 'ablation'], default='development')
    p.add_argument('--phase', choices=['generation', 'timing'], default='generation')
    p.add_argument('--out', type=Path)
    p.add_argument('--old', default='w', choices=list('wsadjlik'))
    p.add_argument('--new', default='j', choices=list('wsadjlik'))
    p.add_argument('--prompt')
    p.add_argument('--image', type=Path)
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--with-full', action='store_true')
    p.add_argument('--methods', nargs='+', choices=list(dict.fromkeys(METHODS+ABLATION_METHODS+TEMPORAL_METHODS)))
    p.add_argument('--limit-scenes', type=int)
    p.add_argument('--plan', action='store_true')
    args = p.parse_args(argv)
    if args.protocol == 'development' and args.old == args.new:
        p.error('Choose two different actions')
    if args.protocol == 'temporal' and args.backbone != 'hy':
        p.error('The released frame-accurate protocol uses HY-WorldPlay')
    if args.image and (args.backbone != 'hy' or args.protocol != 'development'):
        p.error('--image applies to the HY development example')
    if args.phase == 'timing' and args.protocol == 'development':
        p.error('Use a benchmark protocol to collect formal timing')
    if args.limit_scenes is not None and args.limit_scenes < 1:
        p.error('--limit-scenes must be positive')
    groups = choose_groups(args)
    if args.limit_scenes:
        scene_ids = list(dict.fromkeys(g['prompt_index'] for g in groups))[:args.limit_scenes]
        groups = [g for g in groups if g['prompt_index'] in scene_ids]
    if not groups:
        p.error('No matching event/method combinations')
    if args.plan:
        import json
        print(json.dumps(dict(backbone=args.backbone, protocol=args.protocol,
                              scenes=len({g['prompt_index'] for g in groups}),
                              events=sum(len(g['event_pose_indices']) for g in groups),
                              method_events=sum(len(g['event_pose_indices'])*len(g['methods']) for g in groups),
                              methods=list(dict.fromkeys(m for g in groups for m in g['methods'])),
                              first_event=next(common.events(groups[0]))), indent=2))
        return
    if args.backbone == 'hy':
        for group in groups:
            image = Path(group['reference_image'])
            if not image.is_file():
                message = f'Missing fixed initial frame: {image}'
                if image.parent.name == 'vbench_i2v':
                    message += '\nRun python -m swerve.fetch_extension_images first.'
                elif args.image is None:
                    message += '\nExtract Swerve-HY-fixed-inputs.zip into the repository root first.'
                p.error(message)
    if args.out is None:
        p.error('--out is required for inference')
    require_assets(args.backbone)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(backbone=args.backbone, protocol=args.protocol, groups=groups)
    if (old := common.read(out/'manifest.json')) and old != manifest:
        raise SystemExit('Run directory already belongs to a different experiment')
    common.write(out/'manifest.json', manifest)
    configure(out, args.backbone, groups)
    native = importlib.import_module(f'.native.{args.backbone}', __package__)
    native.USE_CAUSAL_CACHE = args.protocol != 'development'
    native.smoke_group = lambda: groups[0] if args.protocol == 'development' else common.development_group()
    if args.protocol == 'development':
        native.development_group = lambda: groups[0]
    if args.protocol == 'temporal':
        from .native import temporal
        temporal.install(native, groups)
    phase = 'smoke' if args.protocol == 'development' else args.phase
    sys.argv = [sys.argv[0], '--phase', phase]
    native.main()


if __name__ == '__main__':
    main()
