"""Copy of orchestrate.summarise_width (rerun package, '11 November panel-width comparison, unchanged') with only the
output path changed: reads <src>/standard and <src>/wide, writes <dest>/panel-width-comparison.json.  Then compares
with the returned file and converts to the units the paper uses.  Run with python3 -I -B."""
import csv, json, sys
from pathlib import Path


def read_json(p):
    return json.loads(Path(p).read_text())


def summarise_width(out, dest):
    narrow, wider = read_json(out / 'standard/manifest.json'), read_json(out / 'wide/SUMMARY.json')
    narrow_memory, wide_memory = read_json(out / 'standard/monitor.json'), read_json(out / 'wide/monitor.json')
    base = narrow['stages']

    def sampled_phase_peak(path, phase):
        with path.open(newline='') as handle:
            samples = [float(row['pss_mb']) for row in csv.DictReader(handle) if row['phase'] == phase and row['pss_mb']]
        return {'peak_pss_mb': max(samples, default=None), 'samples': len(samples)}

    result = {
        'cells': wider['cells'], 'TFs': wider['TFs'], 'seed': wider['seed'],
        'gene_network_s': {'3000': base['gene_network'], '6000': wider['grn_inference_s']},
        'gene_correlation_s': {'3000': base['gene_correlation'], '6000': wider['grn_correlation_s']},
        'gene_network_wide_to_standard_ratio': wider['grn_inference_s'] / base['gene_network'],
        'sampled_stage_pss': {phase: {width: sampled_phase_peak(out / label / 'memory.csv', phase)
                                      for width, label in (('3000', 'standard'), ('6000', 'wide'))}
                              for phase in ('grn_inference', 'grn_correlation')},
        'memory': {'3000_full_workflow_process_pss_mb': narrow_memory['peak_tree_pss_mb'],
                   '6000_GRN_only_process_pss_mb': wide_memory['peak_tree_pss_mb']},
        'scope': 'Same allocation and cells. Timings compare the named stages. Whole-process peaks cover different stage sets.'}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'panel-width-comparison.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


src, dest, returned = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
r = summarise_width(src, dest)
print('matches returned/published panel-width-comparison.json:', r == read_json(returned))
s = read_json(src / 'standard/SUMMARY.json'); m3 = read_json(src / 'standard/monitor.json'); m6 = read_json(src / 'wide/monitor.json')
inf = r['sampled_stage_pss']['grn_inference']
print(f"GRN 3000 genes {r['gene_network_s']['3000']/60:.2f} min; 6000 genes {r['gene_network_s']['6000']/60:.2f} min; ratio {r['gene_network_wide_to_standard_ratio']:.3f}")
print(f"inference-stage peak 3000 {inf['3000']['peak_pss_mb']/1000:.2f} GB; 6000 {inf['6000']['peak_pss_mb']/1000:.2f} GB; ratio {inf['6000']['peak_pss_mb']/inf['3000']['peak_pss_mb']:.3f}")
print(f"whole process 3000 (full workflow) {r['memory']['3000_full_workflow_process_pss_mb']/1000:.2f} GB, {m3['process_wall_s']/60:.2f} min process wall, "
      f"{s['prepared_input_through_export_s']/60:.2f} min prepared input through export")
print(f"whole process 6000 (GRN only) {r['memory']['6000_GRN_only_process_pss_mb']/1000:.2f} GB, {m6['process_wall_s']/60:.2f} min process wall")
w = read_json(src / 'wide/SUMMARY.json')
print('wide GRN+correlation min', round((w['grn_inference_s'] + w['grn_correlation_s']) / 60, 2), '; trees mean/median', w['grn_fit']['fitted_trees_mean'], w['grn_fit']['fitted_trees_median'], '; max_bins', w['grn_fit'].get('max_bins'))
