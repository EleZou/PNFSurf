"""Load confirmed PNFSurf scene defaults before parsing explicit CLI overrides."""
import json
import os
from pathlib import Path


def load(path):return json.loads(Path(path).read_text())


def identify(index,method,source,dataset=None,scene=None):
    aliases=index.get('method_aliases',{})
    method=aliases.get(str(method).lower(),method)
    dataset_aliases={'synthetic':'nerf_synthetic','nerfsynthetic':'nerf_synthetic',
        'nerf-synthetic':'nerf_synthetic','nerf_synthetic':'nerf_synthetic','dtu':'dtu'}
    dataset=dataset_aliases.get(str(dataset).lower(),str(dataset).lower()) if dataset else None
    names=[str(scene).lower()] if scene else [part.lower() for part in reversed(Path(source or '').parts)]
    for name in names:
        normalized='scan'+name if dataset=='dtu' and name.isdigit() else name
        matches=[key for key in index['profiles'] if key.split('/')[1]==method and
                 key.split('/')[2]==normalized and (dataset is None or key.split('/')[0]==dataset)]
        if len(matches)==1:return matches[0]
        if len(matches)>1:raise ValueError('Ambiguous scene; specify --scene_dataset and --scene_name')
    return None


def configure(parser,repository,method,argv=None):
    parser.add_argument('--scene_dataset',default=None,help='Dataset identity for confirmed scene defaults')
    parser.add_argument('--scene_name',default=None,help='Scene identity for confirmed scene defaults')
    parser.add_argument('--no_scene_defaults',action='store_true',help='Use a custom recipe without confirmed scene overrides')
    parser.add_argument('--scene_defaults_plan',action='store_true',help='Show effective scene settings and exit before training')
    known,_=parser.parse_known_args(argv)
    if known.no_scene_defaults:return None
    bundle=Path(repository).parents[1]
    index_path=bundle/'configs/scene_defaults.json'
    if not index_path.exists():return None
    index=load(index_path)
    key=identify(index,method,getattr(known,'source_path',''),known.scene_dataset,known.scene_name)
    if key is None:
        if known.scene_name:parser.error('No confirmed scene profile for the requested dataset/method/scene')
        return None
    profile=load(bundle/index['profiles'][key])
    profile['default_method_config']=str(bundle/profile['default_method_config'])
    recipe=load(profile['default_method_config'])
    settings=dict(recipe['training'],**recipe.get('model',{}))
    supported={action.dest for action in parser._actions}
    unknown=set(settings)-supported
    if unknown:parser.error('Unsupported confirmed scene parameters: '+', '.join(sorted(unknown)))
    parser.set_defaults(**settings)
    # New input calibration is independent of the old model's scale.
    source=Path(getattr(known,'source_path',''))
    initialization=source/'initialization.json'
    dynamic={}
    if (source/'seed.ply').exists():dynamic['ambi_prior_ply']=str(source/'seed.ply')
    if initialization.exists():
        metadata=load(initialization)
        if 'prior_depth_scale' in metadata:dynamic['ambi_prior_scale']=metadata['prior_depth_scale']
    parser.set_defaults(**dynamic)
    profile['_loaded_recipe']=recipe
    print('Confirmed scene defaults: '+key,flush=True)
    return profile


def finalize(parser,args,profile):
    if profile is None:
        if getattr(args,'scene_defaults_plan',False):
            print(json.dumps(dict(confirmed_profile=None,effective_arguments=vars(args)),indent=2));raise SystemExit(0)
        return
    recipe=profile['_loaded_recipe']
    for key,value in recipe.get('runtime_environment',{}).items():os.environ.setdefault(key,str(value))
    selected=profile['checkpoint']
    for name in ['save_iterations','checkpoint_iterations']:
        setattr(args,name,sorted(set(getattr(args,name,[])+[selected,29000,30000])))
    effective={key:getattr(args,key) for key in set(recipe['training'])|set(recipe.get('model',{}))}
    record=dict(dataset=profile['dataset'],method=profile['method'],scene=profile['scene'],
        default_method_config=profile['default_method_config'],selected_mesh_checkpoint=selected,
        source_path=args.source_path,model_path=args.model_path,
        effective_training_and_model=effective,default_initialization=profile['default_initialization'],
        reconstruction=profile['reconstruction'],parameter_search_performed=False,
        explicit_CLI_overrides_preserved=True,GT_read=False)
    if args.scene_defaults_plan:
        print(json.dumps(record,indent=2));raise SystemExit(0)
    # Ensure changed inputs do not silently use a different seed composition.
    source=Path(args.source_path);metadata_path=source/'initialization.json'
    if args.ambi_prior_seed and metadata_path.exists():
        metadata=load(metadata_path);only=bool(args.ambi_prior_da3_only)
        base=metadata.get('base_points')
        if only and base is not None and base!=0:
            parser.error('DA3-only scene default requires a DA3-only prepared seed; regenerate initialization or use --no_scene_defaults')
        if not only and base==0:
            parser.error('Confirmed scene default requires filtered COLMAP + DA3 initialization; use the matching prepared input')
    output=Path(args.model_path)
    if args.model_path:
        output.mkdir(parents=True,exist_ok=True)
        (output/'scene_defaults_applied.json').write_text(json.dumps(record,indent=2)+'\n')
