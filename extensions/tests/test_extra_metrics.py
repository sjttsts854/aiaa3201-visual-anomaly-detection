import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from extensions.extra_metrics import evaluate_pixels, evaluate_pixels_native_streaming, _integrate_until
from extensions.reliability import analyze_scores, selective_decision


def test_exact_pixels_match_sklearn_including_normal_images_and_ties():
    rng = np.random.default_rng(51)
    maps = [rng.integers(0, 8, size=(17, 19)).astype(np.float32) for _ in range(3)]
    masks = [(rng.random((17,19)) > .9).astype(np.uint8) for _ in range(2)]
    masks += [np.zeros((17,19),dtype=np.uint8)]
    result = evaluate_pixels(lambda: zip(maps,masks), max_side=None)
    scores=np.concatenate([x.ravel() for x in maps]);labels=np.concatenate([x.ravel() for x in masks])
    np.testing.assert_allclose(result['pixel_auroc'],roc_auc_score(labels,scores),atol=1e-12)
    np.testing.assert_allclose(result['pixel_ap'],average_precision_score(labels,scores),atol=1e-12)
    assert result['evaluation_protocol']['normal_image_count']==1


def test_perfect_and_constant_aupro():
    mask=np.zeros((10,10),dtype=np.uint8)
    mask[1,1]=1;mask[6:9,6:9]=1
    normal=np.zeros_like(mask)
    perfect=evaluate_pixels([(mask.astype(float),mask),(normal.astype(float),normal)],max_side=None)
    constant=evaluate_pixels([(np.ones_like(mask),mask),(np.ones_like(mask),normal)],max_side=None)
    np.testing.assert_allclose(perfect['aupro_030'],1,atol=1e-7)
    np.testing.assert_allclose(constant['aupro_030'],.15,atol=1e-7)
    np.testing.assert_allclose(constant['pixel_auroc'],.5,atol=1e-12)


def test_aupro_equal_region_weighting_not_equal_positive_pixel_weighting():
    mask=np.zeros((10,10),dtype=np.uint8);mask[1,1]=1;mask[6:9,6:9]=1
    score=np.zeros_like(mask,dtype=float);score[1,1]=2;score[6:9,6:9]=-1
    # One small region detected perfectly, one larger region entirely missed
    # until every normal pixel is predicted positive: PRO remains .5 at FPR .3.
    result=evaluate_pixels([(score,mask)],max_side=None)
    np.testing.assert_allclose(result['aupro_030'],.5,atol=1e-7)


def test_interpolates_at_exact_fpr_limit():
    np.testing.assert_allclose(_integrate_until([0,.2,.4,1],[0,.5,1,1],.3),.1125)


def test_reliability_has_no_label_dependent_threshold_or_confidence():
    cal=np.linspace(0,1,20)
    scores=np.array([.1,.5,.95,1.1,1.7,2.2])
    labels=np.array([0,0,1,0,1,1])
    a=analyze_scores(labels,scores,cal)
    b=analyze_scores(1-labels,scores,cal)
    assert a['threshold']==b['threshold']
    assert a['confidence_scale']==b['confidence_scale']
    assert a['risk_coverage']['coverage']==b['risk_coverage']['coverage']
    assert a['risk_coverage']['confidence_threshold']==b['risk_coverage']['confidence_threshold']
    assert a['operational']['accepted_count']==6


def test_equal_confidence_ties_are_never_split_by_input_order():
    cal=np.linspace(0,1,20);threshold=np.percentile(cal,95)
    score=np.array([threshold-.5,threshold+.5,threshold-.5,threshold+.5])
    labels=np.array([0,0,1,1])
    a=analyze_scores(labels,score,cal)
    b=analyze_scores(labels[::-1],score[::-1],cal)
    assert a['risk_coverage']==b['risk_coverage']


def test_native_streaming_exact_against_global_sort_and_sklearn():
    for seed in range(5):
        rng=np.random.default_rng(seed)
        maps=[rng.integers(0,20,size=(27,33)).astype(np.float32) for _ in range(4)]
        masks=[(rng.random((27,33))>.94).astype(np.uint8) for _ in range(3)]
        masks.append(np.zeros((27,33),dtype=np.uint8))
        actual=evaluate_pixels_native_streaming(lambda:zip(maps,masks))
        expected=evaluate_pixels(lambda:zip(maps,masks),max_side=None)
        labels=np.concatenate([x.ravel() for x in masks]);scores=np.concatenate([x.ravel() for x in maps])
        np.testing.assert_allclose(actual['pixel_auroc'],roc_auc_score(labels,scores),atol=1e-12)
        np.testing.assert_allclose(actual['pixel_ap'],average_precision_score(labels,scores),atol=1e-12)
        np.testing.assert_allclose(actual['aupro_030'],expected['aupro_030'],atol=1e-7)


def test_native_streaming_preserves_score_precision_and_extreme_rankings():
    mask=np.zeros((5,5),dtype=np.uint8);mask[2,2]=1
    for score in (mask.astype(float),1-mask.astype(float),np.ones_like(mask,dtype=float)):
        actual=evaluate_pixels_native_streaming(lambda:[(score,mask)])
        expected=evaluate_pixels([(score,mask)],max_side=None)
        for key in ['pixel_auroc','pixel_ap','aupro_030']:
            np.testing.assert_allclose(actual[key],expected[key],atol=1e-7)


def test_runtime_selective_policy_displays_uncertain():
    cal=np.linspace(0,1,20)
    threshold=np.percentile(cal,95)
    assert selective_decision(threshold,cal)['decision']=='UNCERTAIN'
    assert selective_decision(0,cal)['decision']=='OK'
    assert selective_decision(2,cal)['decision']=='NG'
    assert selective_decision(threshold,cal,margin_band=0)['decision']=='OK'


def test_valid_support_excludes_invalid_highscore_negatives():
    mask=np.zeros((7,9),dtype=np.uint8);mask[3,3:5]=1
    valid=np.ones_like(mask,dtype=bool);valid[:2,:]=False
    score=mask.astype(float);score[~valid]=100
    for evaluator in (evaluate_pixels_native_streaming,lambda pairs:evaluate_pixels(pairs,max_side=None)):
        actual=evaluator(lambda:[(score,mask,valid)])
        for key in ('pixel_auroc','pixel_ap','aupro_030'):np.testing.assert_allclose(actual[key],1,atol=1e-7)
        assert actual['evaluation_protocol']['evaluated_pixel_count']==int(valid.sum())
