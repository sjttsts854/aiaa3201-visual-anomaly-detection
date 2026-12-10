"""Prepare the reviewable repository archive after final verification; no upload."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from protocol import ROOT,write_json

CODE=('protocol.py','template.py','metrics.py','memory_selection.py','download_data.py',
      'prepare_data.py','setup_sources.py','bootstrap_model.py','run_experiment.py','run_suite.py',
      'summarize.py','compare.py','audit_results.py','restore_template_maps.py','final_analysis.py',
      'final_figures.py','benchmark_efficiency.py','demo.py','package_demo.py',
      'package_submission.py','package_pipeline.py','sharing/README.md','requirements.txt','requirements-lock.txt','requirements-repro-lock.txt',
      'README.md','.gitignore','NOTICE.md')
REPORT_FILES=('main.tex','references.bib','cvpr.sty','ieeenat_fullname.bst',
              'assets/pipeline.pdf','assets/full_macro_table.tex',
              'assets/full_category_image_auroc.tex','assets/full_category_pixel_auroc.tex',
              'assets/full_paired_differences.pdf','assets/full_paired_differences.png',
              'assets/full_resources.tex','assets/repeated_timing_table.tex',
              'assets/repeated_timing.pdf','assets/repeated_timing.png',
              'assets/diagnostics.png','assets/diagnostics.json',
              'assets/tiny_defect_zooms.png','assets/tiny_defect_zooms.json')
EVIDENCE=('reference_manifest.json','source_versions.json','data_source.json','environment.json',
          'improvement_plan.json','audit_full.json','results.csv','summary.json','final_analysis.json',
          'inference_validation.json','demo_validation.json','fresh_environment_validation.json',
          'efficiency_benchmark_plan.json','efficiency_benchmark.json','report_validation.json',
          'packaged_demo_validation.json','demo_gui_validation.json','report_values.json',
          'suite_state.json','selected_1cls.csv','storage_cleanup.json',
          'pruned_template_maps.json','audit_full_metadata.json')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inventory-only',action='store_true');args=parser.parse_args()
    files=[ROOT/name for name in CODE]
    files +=[ROOT/'report'/name for name in REPORT_FILES]
    files +=[ROOT/'outputs'/name for name in EVIDENCE]
    for method in ('template','anomalydino','random_memory','coverage_memory','balanced_memory'):
        for name in ('config.json','metrics.json','resources.json','predictions.json','compression.json'):
            files+=sorted((ROOT/'outputs'/method).glob(f'*/shot_*/seed_*/{name}'))
    files.append(ROOT/'output/pdf/project2_report.pdf')
    missing=[str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    print(json.dumps({'files_present':sum(p.is_file() for p in files),'missing_required':missing},indent=2))
    if args.inventory_only:return
    if missing:raise RuntimeError('Finish required files before packaging final submission')
    audit=json.loads((ROOT/'outputs/audit_full.json').read_text())
    report=json.loads((ROOT/'outputs/report_validation.json').read_text())
    fresh=json.loads((ROOT/'outputs/fresh_environment_validation.json').read_text())
    demo=json.loads((ROOT/'outputs/packaged_demo_validation.json').read_text())
    if not audit['complete'] or audit['counts']['verified']!=360:raise RuntimeError('Full protocol audit is incomplete')
    current=json.loads((ROOT/'outputs/audit_full_metadata.json').read_text())
    if not current['complete'] or current['counts']['verified']!=360 or current.get('validation_scope')!='metadata':
        raise RuntimeError('Post-cleanup metadata audit is incomplete')
    if report['status']!='final' or not 6<=report['body_pages']<=8:raise RuntimeError('Final report verification is incomplete')
    if fresh.get('gpu_inference')!='passed':raise RuntimeError('Independent GPU demo validation is incomplete')
    if demo['status']!='passed' or demo['archive_sha256']!=hashlib.sha256((ROOT/'submission/anomaly_demo.zip').read_bytes()).hexdigest():
        raise RuntimeError('Current demo archive does not match independently validated package')
    final_pdf=ROOT/'output/pdf/project2_report.pdf'
    if hashlib.sha256(final_pdf.read_bytes()).hexdigest()!=report['sha256']:raise RuntimeError('Final PDF changed since verification')
    target=ROOT/'submission/project2_repository.zip';target.parent.mkdir(exist_ok=True)
    hashes={}
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(set(files)):
            relative=path.relative_to(ROOT).as_posix()
            if relative.startswith('outputs/'):relative='results/'+relative[len('outputs/'):]
            content=path.read_bytes()
            if path.suffix=='.json':
                text=content.decode('utf-8').replace(str(ROOT).replace('\\','\\\\'),'<PROJECT_ROOT>').replace(ROOT.as_posix(),'<PROJECT_ROOT>')
                content=text.encode('utf-8')
            archive.writestr('project2/'+relative,content)
            hashes[relative]=hashlib.sha256(content).hexdigest()
        archive.writestr('project2/RELEASE_SHA256SUMS.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:raise RuntimeError('Repository archive failed integrity check')
    write_json(ROOT/'outputs/submission_package.json',{'path':str(target),'files':len(hashes),'bytes':target.stat().st_size,
        'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'published':False,
        'publication_note':'Local reviewable repository archive only. Public GitHub destination is intentionally blank.'})
    print(target)


if __name__=='__main__':main()
