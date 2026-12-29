"""Acceptance checks against generated artifacts; run after run_all.py."""
import csv
import json
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def rows(relative):
    with (ROOT/relative).open(newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


def load(relative):
    return json.loads((ROOT/relative).read_text(encoding='utf-8'))


class ProjectTests(unittest.TestCase):
    def test_iris_holdout(self):
        source=rows('data/iris.csv'); split=rows('outputs/iris_split.csv'); pred=rows('outputs/iris_test_predictions.csv')
        self.assertEqual(len(source),150)
        self.assertEqual(len(split),150)
        train={r['sample_id'] for r in split if r['split']=='train'}
        test={r['sample_id'] for r in split if r['split']=='test'}
        self.assertEqual((len(train),len(test)),(112,38))
        self.assertFalse(train & test)
        self.assertEqual(test,{r['sample_id'] for r in pred})
        metrics=load('outputs/classification_summary.json')['iris']
        for model,column in zip(metrics,['tree_prediction','forest_prediction']):
            self.assertAlmostEqual(model['accuracy'],sum(r[column]==r['actual'] for r in pred)/len(pred))
            self.assertEqual(sum(map(sum,model['confusion_matrix'])),38)
            self.assertTrue(0<=model['macro_f1']<=1)

    def test_wine_cv(self):
        wine=rows('data/wine.csv'); fold_assign=rows('outputs/wine_fold_assignment.csv')
        folds=rows('outputs/wine_cv_folds.csv'); summary=rows('outputs/wine_cv_summary.csv')
        self.assertEqual(len(wine),178)
        self.assertEqual(len(fold_assign),178)
        self.assertEqual(len({r['sample_id'] for r in fold_assign}),178)
        self.assertEqual(len(folds),25); self.assertEqual(len(summary),5)
        for model in summary:
            values=[float(r['macro_f1']) for r in folds if r['model']==model['model']]
            self.assertEqual(len(values),5)
            self.assertAlmostEqual(float(model['mean_macro_f1']),float(np.mean(values)))
            self.assertAlmostEqual(float(model['std_macro_f1']),float(np.std(values)))
            self.assertGreaterEqual(float(model['mean_fit_seconds']),0)

    def test_clustering_and_pca(self):
        summaries=load('outputs/clustering_summary.json')
        for name,key,count in [('shopping_30','independent',30),('workshop_original','workshop_original',41),('workshop_moved_outlier','workshop_moved',41)]:
            raw=rows(f'data/{name}.csv'); assigned=rows(f'outputs/{name}_assignments.csv'); s=summaries[key]
            self.assertEqual(len(raw),count); self.assertEqual(len(assigned),count)
            self.assertEqual(len({r['id'] for r in raw}),count)
            self.assertEqual([r['id'] for r in raw],[r['id'] for r in assigned])
            self.assertAlmostEqual(sum(s['pca_variance_ratios']),1)
            self.assertAlmostEqual(s['one_pc_retained'],s['pca_variance_ratios'][0])
            z=np.array([[float(r['visits_z']),float(r['spending_z'])] for r in assigned])
            np.testing.assert_allclose(z.mean(axis=0),[0,0],atol=1e-10)
            np.testing.assert_allclose(z.std(axis=0),[1,1],atol=1e-10)
            for method,col in [('K-means','kmeans'),('Hierarchical','hierarchical'),('DBSCAN','dbscan')]:
                labels=[int(r[col]) for r in assigned]
                actual={str(int(v)):int(n) for v,n in zip(*np.unique(labels,return_counts=True))}
                self.assertEqual(s['counts'][method],actual)
                if method!='DBSCAN': self.assertEqual(len(actual),2); self.assertNotIn('-1',actual)
            self.assertEqual(s['noise_ids']['DBSCAN'],[int(r['id']) for r in assigned if r['dbscan']=='-1'])

    def test_outlier_only_change(self):
        original=rows('data/workshop_original.csv'); moved=rows('data/workshop_moved_outlier.csv')
        self.assertEqual(original[:-1],moved[:-1]); self.assertNotEqual(original[-1],moved[-1])
        self.assertEqual((float(moved[-1]['visits']),float(moved[-1]['spending'])),(2.1,102))
        self.assertEqual(len(load('outputs/clustering_summary.json')['outlier_comparison']),3)

    def test_plots_and_reports(self):
        for name in ['iris_confusion_matrices','wine_ensemble_comparison','shopping_30_raw','shopping_30_pca_clusters','workshop_original_pca_clusters','workshop_moved_outlier_pca_clusters']:
            self.assertTrue((ROOT/'plots'/f'{name}.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
        for name in ['classification_report','clustering_report','guided_practice']:
            self.assertGreater((ROOT/'reports'/f'{name}.md').stat().st_size,200)
        for name in ['lesson','ensemble_comparison','cluster_comparison','classification','shopping_groups','guided_practice']:
            self.assertGreater((ROOT/'outputs'/f'{name}.txt').stat().st_size,20)


if __name__=='__main__':
    unittest.main()
