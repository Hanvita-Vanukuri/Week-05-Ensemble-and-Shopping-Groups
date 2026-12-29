"""Independent 30-point shopping task and Sheet 3 outlier experiment."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from common import SEED, DATA, OUTPUT, PLOTS, REPORTS, write_csv, write_json, write_text


def independent_data():
    # Exactly 30 fictional points, deliberately separate from the 41-point workshop.
    rng=np.random.default_rng(SEED)
    return np.vstack([rng.normal([3,120],[.35,10],size=(15,2)),
                      rng.normal([9,320],[.45,12],size=(14,2)), [[17,65]]])


def workshop_data():
    rng=np.random.default_rng(SEED)
    return np.vstack([rng.normal([2,100],[.3,5],size=(20,2)),
                      rng.normal([8,300],[.3,5],size=(20,2)),[[15,20]]])


def experiment(X, name, eps):
    scaler=StandardScaler()
    Z=scaler.fit_transform(X)
    models={'K-means':KMeans(n_clusters=2,n_init=10,random_state=SEED),
            'Hierarchical':AgglomerativeClustering(n_clusters=2,linkage='ward'),
            'DBSCAN':DBSCAN(eps=eps,min_samples=3)}
    assignments={key:model.fit_predict(Z) for key,model in models.items()}
    pca=PCA(n_components=2)
    coords=pca.fit_transform(Z)
    pca1=PCA(n_components=1).fit(Z)
    counts={key:{str(int(label)):int(count) for label,count in zip(*np.unique(labels,return_counts=True))}
            for key,labels in assignments.items()}
    np.set_printoptions(precision=6)
    print(f'\n{name}: n={len(X)}, eps={eps}, min_samples=3, k=2')
    for key,value in counts.items():
        print(f'  {key}: {value}, noise IDs: {(np.flatnonzero(assignments[key]==-1)+1).tolist()}')
    print('  PCA variance ratios:',pca.explained_variance_ratio_)
    print('  PCA components (rows):',pca.components_)
    print(f'  One PC retains {pca1.explained_variance_ratio_[0]:.6f} of variance.')
    write_csv(DATA/f'{name}.csv',['id','visits','spending'],[[i+1,*x] for i,x in enumerate(X)])
    write_csv(OUTPUT/f'{name}_assignments.csv',
              ['id','visits_z','spending_z','PC1','PC2','kmeans','hierarchical','dbscan'],
              [[i+1,*z,*c,*[int(v[i]) for v in assignments.values()]] for i,(z,c) in enumerate(zip(Z,coords))])
    summary={'sample_count':len(X),'eps':eps,'min_samples':3,'n_clusters':2,'n_init':10,'seed':SEED,
             'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
             'counts':counts,'noise_ids':{k:(np.flatnonzero(v==-1)+1).tolist() for k,v in assignments.items()},
             'pca_variance_ratios':pca.explained_variance_ratio_.tolist(),'pca_components':pca.components_.tolist(),
             'one_pc_retained':float(pca1.explained_variance_ratio_[0]), 'kmeans_inertia':float(models['K-means'].inertia_)}
    # A consistent color legend within each algorithm; labels are not aligned across panels.
    colors={-1:'#111827',0:'#2563eb',1:'#e07818',2:'#059669',3:'#9333ea'}
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.5),layout='constrained')
    for ax,(key,labels) in zip(axes,assignments.items()):
        for label in np.unique(labels):
            mask=labels==label
            ax.scatter(coords[mask,0],coords[mask,1],s=38,c=colors.get(label,'#64748b'),
                       marker='x' if label==-1 else 'o',label='Noise (-1)' if label==-1 else f'Cluster {label}',alpha=.85)
        point=coords[-1]
        dx=-46 if point[0]>np.median(coords[:,0]) else 46
        dy=-20 if point[1]>np.median(coords[:,1]) else 20
        ax.scatter(*point,facecolors='none',edgecolors='#111827',s=96,linewidths=1,zorder=5)
        ax.annotate(f'ID {len(X)}',xy=point,xytext=(dx,dy),textcoords='offset points',
                    fontsize=9,ha='center',va='center',arrowprops={'arrowstyle':'-','color':'#111827','lw':.8})
        ax.set_title(key); ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'); ax.legend(fontsize=8); ax.grid(alpha=.17)
    fig.suptitle(f'{name.replace("_"," ").title()}: cluster assignments on PCA coordinates (n={len(X)})')
    fig.savefig(PLOTS/f'{name}_pca_clusters.png',dpi=160); plt.close(fig)
    if name=='shopping_30':
        fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
        ax.scatter(X[:,0],X[:,1],c='#2563eb',s=44,alpha=.8)
        ax.scatter(*X[-1],c='#d97706',marker='D',s=75,label='Isolated synthetic point')
        ax.set_xlabel('Visits (synthetic numeric feature)'); ax.set_ylabel('Spending (arbitrary currency units)')
        ax.set_title('Independent shopping inputs: 30 observations'); ax.legend(); ax.grid(alpha=.2)
        fig.savefig(PLOTS/'shopping_30_raw.png',dpi=160); plt.close(fig)
    return summary,assignments


def describe(s):
    rows=[]
    for name,counts in s['counts'].items():
        clusters=sum(k!='-1' for k in counts)
        noise=counts.get('-1',0)
        rows.append(f"| {name} | {clusters} | {noise} | {', '.join(f'{k}: {v}' for k,v in counts.items())} |")
    return rows


def main():
    independent, _=experiment(independent_data(),'shopping_30',eps=.35)
    X=workshop_data()
    baseline,labels0=experiment(X,'workshop_original',eps=.35)
    moved=X.copy(); moved[-1]=[2.1,102]
    changed,labels1=experiment(moved,'workshop_moved_outlier',eps=.35)
    comparison=[]
    for method in labels0:
        a,b=labels0[method],labels1[method]
        # Partition similarity is invariant to arbitrary renumbering of cluster IDs.
        ari=float(adjusted_rand_score(a,b))
        relation_a=(a[:,None]==a[None,:]); relation_b=(b[:,None]==b[None,:])
        affected=(np.flatnonzero(np.any(relation_a!=relation_b,axis=1))+1).tolist()
        row={'method':method,'partition_ari':ari,'unchanged_input_partition_ari':float(adjusted_rand_score(a[:-1],b[:-1])), 'changed_comembership_ids':affected,
             'noise_ids_before':baseline['noise_ids'][method],'noise_ids_after':changed['noise_ids'][method]}
        comparison.append(row)
        print(f"{method} outlier move: ARI={ari:.4f}; changed co-membership IDs={affected}; noise {row['noise_ids_before']} -> {row['noise_ids_after']}")
    write_json(OUTPUT/'clustering_summary.json',{'independent':independent,'workshop_original':baseline,'workshop_moved':changed,'outlier_comparison':comparison})
    lines=['# Clustering Observations Report','','## 1. Independent 30-observation shopping experiment',
           'Synthetic data only: visits and spending are fictional numeric features (not real customers or proven customer categories). Seed 42. Generate 15 points near (3,120), 14 near (9,320) and one isolated point at (17,65).',
           'StandardScaler fits to the entire unlabeled dataset for this descriptive exercise. K-means: k=2, n_init=10, seed 42. Hierarchical: 2 clusters, Ward linkage. DBSCAN: eps=0.35, min_samples=3. No target labels are supplied.',
           '', '| Method | Non-noise clusters | Noise points | Label: count |','|---|---:|---:|---|']
    lines += describe(independent)
    lines += ['',f"K-means inertia (scaled squared distances): {independent['kmeans_inertia']:.6f}. DBSCAN noise IDs: {independent['noise_ids']['DBSCAN']}. K-means and hierarchical assign all points; DBSCAN can mark noise. Cluster IDs have no intrinsic ordering; counts are not supervised accuracy.",
              '![Raw input](../plots/shopping_30_raw.png)','![Independent PCA coordinates](../plots/shopping_30_pca_clusters.png)', '', '## 2. PCA representation experiment']
    for title,s in [('Independent 30',independent),('Original workshop 41',baseline),('Moved outlier workshop 41',changed)]:
        r=s['pca_variance_ratios']; lines += [f"- {title}: PC1={r[0]:.6f}, PC2={r[1]:.6f}; sum={sum(r):.6f}. One component retains {s['one_pc_retained']:.2%}, discarding {1-s['one_pc_retained']:.2%} of scaled variance.",f"  Component vectors [visits, spending]: `{np.round(s['pca_components'],6).tolist()}`."]
    lines += ['','Components maximize retained variance, not predictive accuracy. Their signs may flip with no substantive change. Positive/negative component weights describe directions in standardized feature space. Two PCs retain all two-dimensional variance; reducing to one loses the second direction. Different original units would otherwise influence raw Euclidean distances. For a supervised holdout, fit scaling and PCA within training only.', '', '## 3. Reproduce the 41-point workshop and move the isolated point',
        'Exact original Sheet 3 generation: 20 points near (2,100), 20 near (8,300), plus (15,20). Change only the last point to (2.1,102), near the first group, then refit the scaler, clustering and PCA with the same settings.', '', '### Original workshop',
        '| Method | Non-noise clusters | Noise points | Label: count |','|---|---:|---:|---|']
    lines+=describe(baseline)+['','![Original workshop](../plots/workshop_original_pca_clusters.png)','','### Moved outlier workshop','| Method | Non-noise clusters | Noise points | Label: count |','|---|---:|---:|---|']+describe(changed)
    lines+=['','![Moved outlier workshop](../plots/workshop_moved_outlier_pca_clusters.png)','','### Assignment changes','| Method | Partition ARI (all 41) | ARI (unchanged 40) | Points whose co-membership changed | Noise IDs before → after |','|---|---:|---:|---:|---|']
    for row in comparison:
        lines += [f"| {row['method']} | {row['partition_ari']:.4f} | {row['unchanged_input_partition_ari']:.4f} | {len(row['changed_comembership_ids'])} | {row['noise_ids_before']} → {row['noise_ids_after']} |"]
    lines += ['', 'ARI here compares two partitions of the same IDs, not predictions with ground truth. It is invariant to cluster-label permutations; noise is treated as a group for this diagnostic, so noise membership is reported separately. A point is counted as changed when its same-label relationship with any observation changes. Scaling statistics also change after moving the last point. The all-41 ARI detects changes including the moved point; the unchanged-40 ARI checks whether the other points were regrouped. A changed partition or noise status is consistent with distance/density sensitivity; unchanged partitions can also be reasonable.', '', '## 4. Evidence and limitations',
    'See data/shopping_30.csv, workshop_original.csv and workshop_moved_outlier.csv for original numeric inputs; outputs/*_assignments.csv for scaled features, PCA coordinates and cluster labels; outputs/clustering_summary.json for counts, PCA loadings, exact changed IDs and scaling statistics; outputs/shopping_groups.txt for actual execution output. All data are synthetic. Findings are sensitive to representation, parameters and generated samples and cannot establish real customer segments.']
    write_text(REPORTS/'clustering_report.md','\n'.join(lines))


if __name__=='__main__':
    main()
