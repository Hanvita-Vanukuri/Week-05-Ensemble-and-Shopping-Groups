"""Compute the eight Sheet 3 guided exercises, including changed conditions."""
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from common import REPORTS, write_text


def main():
    lines=['# Sheet 3 Guided Practice (5.1–5.8)','']
    def item(title,*body):
        lines.extend(['## '+title,*body,''])
    p=np.array([8,10,12,10,15]); actual=11
    item('5.1 Aggregate ensemble predictions', f'Mean = {p.mean():g}; absolute error = {abs(p.mean()-actual):g}.', f'After adding 3: mean = {(p+3).mean():g}; error = {abs((p+3).mean()-actual):g}.','Averaging may cancel errors, but not always.')
    ids=set('ABCDE'); draws=['ABBDE','AACCE']
    item('5.2 Bootstrap diversity', *[f'Draw {i}: unique = {", ".join(sorted(set(draw)))}; OOB = {", ".join(sorted(ids-set(draw)))}.' for i,draw in enumerate(draws,1)],'Repeated records contribute multiple sample positions, not new independent observations.')
    item('5.3 Forest settings','Illustrative F1: 20 trees 0.810, 100 trees 0.820, 500 trees 0.821; fit times: 1, 4, 21 seconds.',f'20→100: gain {0.82-0.81:.3f}, extra 3s. 100→500: gain {0.821-0.82:.3f}, extra 17s.', '100 is a plausible candidate, subject to validation uncertainty, model size and inference latency.')
    target=np.array([8,12,16]); initial=np.array([12,12,12]); step=np.array([-2,0,2]); new=initial+.5*step; full=initial+step
    item('5.4 Boosting step', f'Initial SSE = {np.sum((target-initial)**2):g}.', f'Rate 0.5: predictions {new.tolist()}, residuals {(target-new).tolist()}, SSE {np.sum((target-new)**2):g}.',f'Rate 1: predictions {full.tolist()}, SSE {np.sum((target-full)**2):g}. Smaller rate may still generalize better.')
    customers=np.array([[2,100],[3,120],[20,110]],dtype=float)
    def dist(arr): return [round(float(np.linalg.norm(arr[i]-arr[j])),3) for i,j in [(0,1),(0,2),(1,2)]]
    item('5.5 Clustering representation',f'Raw distances AB, AC, BC = {dist(customers)}.',f'Standardized distances = {dist(StandardScaler().fit_transform(customers))}.',f'After converting spending to thousands: {dist(customers/np.array([1,1000]))}.','Feature scale changes apparent similarity. Standardization is a justified choice here, not universally best.')
    points=np.array([2,4,6,20,24]); centers=np.array([2,24]); labels=np.argmin(abs(points[:,None]-centers),axis=1); updated=np.array([points[labels==i].mean() for i in range(2)])
    item('5.6 K-means centroid update',f'Groups: {points[labels==0].tolist()}, {points[labels==1].tolist()}; updated centers {updated.tolist()}.',f'Initial inertia {np.sum((points-centers[labels])**2):g}; updated inertia {np.sum((points-updated[labels])**2):g}.')
    points=np.array([0,.1,.2,2,2.1,5]).reshape(-1,1)
    item('5.7 DBSCAN neighborhoods',f'eps=.15, min_samples=2: {DBSCAN(eps=.15,min_samples=2).fit_predict(points).tolist()}. Groups near 0 and 2; 5 is noise.',f'eps=.05: {DBSCAN(eps=.05,min_samples=2).fit_predict(points).tolist()}. All noise; self is counted.')
    cumulative=np.cumsum([.48,.32,.12,.08]); item('5.8 PCA components',f'Cumulative ratios: {np.round(cumulative,2).tolist()}.',f'At least 90%: {np.searchsorted(cumulative,.9)+1} components. At least 80%: {np.searchsorted(cumulative,.8)+1} components. Retained variance is not predictive accuracy.')
    report='\n'.join(lines); print(report); write_text(REPORTS/'guided_practice.md',report)


if __name__=='__main__':
    main()
