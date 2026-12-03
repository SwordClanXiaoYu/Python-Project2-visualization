"""按 main.py 的数据划分与模型设置，复现任务 1–3 终稿与绘图敏感性对照。"""
import argparse
import json
from pathlib import Path
import platform

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tasks as t
import report_panels as panels

XY = ((.6, 7.3), (-.1, 2.8))
GRIDS_2D = ((4, 3), (13, 9), (160, 120))          # x₃、x₄ 的点数（不是行、列顺序）
GRIDS_3D = ((5, 7, 5), t.PROBE_GRID, (17, 23, 17))      # x₂、x₃、x₄
VIEWS = ((22, -57), t.CAMERA_VIEW, (33, -148))          # 仰角、方位角（度）


def export(fig, out, name):
    pdf_dir = out / 'vector'
    pdf_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.png', dpi=320, facecolor='white')
    fig.savefig(pdf_dir / f'{name}.pdf', dpi=320, facecolor='white')
    plt.close(fig)


def grid_xy(nx, ny, centers=False):
    def spans(bounds, n):
        a,b = bounds
        return a+(b-a)*(np.arange(n)+.5)/n if centers else np.linspace(a,b,n)
    return np.meshgrid(spans(XY[0],nx), spans(XY[1],ny))


def grid_eval(model, scaler, xx, yy):
    p = model.predict_proba(scaler.transform(np.c_[xx.ravel(),yy.ravel()])).reshape(*xx.shape,-1)
    return model.classes_[p.argmax(-1)], p


def sampling_2d(out, fitted, scaler):
    fig, panels = plt.subplots(2,3,layout='constrained',sharex=True,sharey=True)
    t.paper_size(fig,180,92)
    rx,ry = grid_xy(480,360,centers=True)
    data = {}
    for row,(name, model) in enumerate(fitted.items()):
        actual, _ = grid_eval(model,scaler,rx,ry); rows = []
        for ax,(nx,ny) in zip(panels[row], GRIDS_2D):
            xx,yy = grid_xy(nx,ny); labels,_ = grid_eval(model,scaler,xx,yy)
            # 正式图单元按最近探测点填色；在独立细网格中心与模型直接预测比较。
            ix = np.floor((rx-xx.min())/np.ptp(xx)*(nx-1)+.5).astype(int)
            iy = np.floor((ry-yy.min())/np.ptp(yy)*(ny-1)+.5).astype(int)
            err = int(np.count_nonzero(labels[iy,ix] != actual))
            rows.append(dict(grid=[nx,ny], mismatch=err, reference=actual.size))
            t.draw_regions(ax,xx,yy,labels)
            ax.set(xticks=[1,3,5,7],yticks=[0,1,2]); ax.tick_params(labelsize=t.NOTE_PT)
            if row==0: ax.set_title(f'{nx} × {ny} probes')
            if row==1: ax.set_xlabel('Petal length (cm)',fontsize=t.TICK_PT)
            if ax is panels[row,0]:
                ax.set_ylabel(('Logistic regression' if row==0 else 'Random forest')+'\nPetal width (cm)',fontsize=t.TICK_PT)
        data[name]=rows
    export(fig,out,'sampling_2d'); return data


# 40 × 30 补在课件的中、细网格之间，用来区分整体渐变和局部阈值。
PROBABILITY_GRIDS = (*GRIDS_2D[:2], (40, 30), GRIDS_2D[-1])


def probability_sampling(out, fitted, scaler):
    """每个模型一张对照图：列固定物种，行只改变绘图网格，不重训模型。"""
    rx, ry = grid_xy(480, 360, centers=True)
    result = {'reference_grid': [480, 360], 'reference_locations': rx.size,
              'units': 'probability (0..1)', 'models': {}}
    for name, model in fitted.items():
        display_name = {'logistic': 'Logistic regression', 'forest': 'Random forest'}[name]
        species = [t.SPECIES[k] for k in model.classes_]
        _, reference = grid_eval(model, scaler, rx, ry)
        direct_a = model.predict_proba(scaler.transform([t.PROBE_A]))[0]
        rows = []
        fig = plt.figure(); t.paper_size(fig, 180, 156)
        gs = fig.add_gridspec(len(PROBABILITY_GRIDS), len(species), left=.18, right=.98,
                              top=.89, bottom=.16, wspace=.10, hspace=.14)
        fig.text(.18, .981, display_name, fontsize=t.HEADING_PT, weight='bold', va='top')
        fig.text(.112, .902, r'$n_3 \times n_4$', ha='right', fontsize=t.LABEL_PT)
        for row, (nx, ny) in enumerate(PROBABILITY_GRIDS):
            xx, yy = grid_xy(nx, ny); _, prob = grid_eval(model, scaler, xx, yy)
            # shading='nearest'：背景每个位置读取最近的网格点，不做概率插值。
            ix = np.abs(rx[0, :, None] - xx[0]).argmin(axis=1)
            iy = np.abs(ry[:, 0, None] - yy[:, 0]).argmin(axis=1)
            diff = np.abs(prob[iy[:, None], ix] - reference)
            ay = np.abs(yy[:, 0] - t.PROBE_A[1]).argmin(); ax_ = np.abs(xx[0] - t.PROBE_A[0]).argmin()
            rows.append({'grid': [nx, ny], 'locations': nx*ny, 'mae': float(diff.mean()),
                         'mae_by_class': diff.mean(axis=(0, 1)).tolist(),
                         'nearest_probe_to_A_cm': [float(xx[ay, ax_]), float(yy[ay, ax_])],
                         'displayed_probability_at_A': prob[ay, ax_].tolist()})
            label = rf'${nx} \times {ny}$'
            for col, class_name in enumerate(species):
                ax = fig.add_subplot(gs[row, col]); im = ax.pcolormesh(
                    xx, yy, prob[..., col], cmap=t.PROB_CMAP, vmin=0, vmax=1,
                    shading='nearest', rasterized=True)
                ax.set(xticks=[1, 3, 5, 7], yticks=[0, 1, 2], xlim=XY[0], ylim=XY[1])
                ax.tick_params(labelsize=t.TICK_PT, labelbottom=(row==len(PROBABILITY_GRIDS)-1),
                               labelleft=(col==0), length=2.4, pad=2)
                if row == 0: ax.set_title(class_name, fontsize=t.LABEL_PT, fontstyle='italic', pad=4)
                if col == 0:
                    pos = ax.get_position()
                    fig.text(.112, (pos.y0+pos.y1)/2, label, ha='right', va='center', fontsize=t.LABEL_PT)
                t.mark_a(ax)
            # 四档都保留逐格版；160 × 120 版可与正文等值带仅比较画法。
            single, axes = plt.subplots(1, 3, layout='constrained')
            t.plot_probabilities(axes, xx, yy, prob, species, style='cells')
            if (nx, ny) != GRIDS_2D[-1]:
                single.suptitle(f'{display_name}  ·  {label} probes', fontsize=t.HEADING_PT)
            export(single, out/'probability_grids', f'{name}_probabilities_{nx}x{ny}')
        fig.text(.023, .52, t.LABELS[2], rotation=90, ha='center', va='center', fontsize=t.LABEL_PT)
        fig.text(.58, .100, t.LABELS[1], ha='center', fontsize=t.LABEL_PT)
        fig.text(.468, .042, r'$P(Y=k\mid x_3,x_4)$', ha='right', va='center', fontsize=t.LABEL_PT)
        bar_ax = fig.add_axes([.485, .035, .30, .014])
        cb = fig.colorbar(im, cax=bar_ax, orientation='horizontal', ticks=[0,.25,.5,.75,1]); cb.outline.set_linewidth(.5)
        cb.ax.tick_params(labelsize=t.NOTE_PT, pad=1.5)
        export(fig, out, name+'_probability_sampling')
        result['models'][name] = {'class_order': species, 'direct_probability_at_A': direct_a.tolist(), 'rows': rows}
    return result


def triples(out, model, X, y, density):
    fig = plt.figure(); t.paper_size(fig,180,74)
    fig.subplots_adjust(left=.055,right=.96,top=.85,bottom=.20,wspace=.46)
    for i,(counts,view) in enumerate(zip(GRIDS_3D, VIEWS)):
        ax = fig.add_subplot(1,3,i+1,projection='3d')
        if density:
            im = t.draw_cloud(ax,model,X,y,counts=counts,view=t.CAMERA_VIEW,compact=True)
            title = ' × '.join(map(str,counts))+f'  ({np.prod(counts):,})'
        else:
            t.draw_boundary(ax,model,X,y,view=view,compact=True)
            title = f'{view[0]}° / {view[1]}°'
        ax.set_title(title,fontsize=t.LABEL_PT,pad=0,fontweight='bold' if i==1 else 'normal')
    if density:
        cbax=fig.add_axes([.60,.098,.19,.025]); cb=fig.colorbar(im,cax=cbax,orientation='horizontal',ticks=[0,.5,1]); cb.ax.tick_params(labelsize=t.NOTE_PT,pad=1); fig.text(.465,.095,'P(virginica)',fontsize=t.TICK_PT)
    fig.legend(handles=[t.species_key(1),t.species_key(2)],loc='center',bbox_to_anchor=(.23 if density else .5,.105),ncol=2,frameon=False,prop={'size': t.TICK_PT, 'style': 'italic'},handlelength=1.2)
    export(fig,out,'sampling_3d' if density else 'views_3d')


def run(out):
    d=load_iris(); X,y=d.data[:,2:4],d.target
    train,val=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=42)
    s=StandardScaler().fit(X[train]); fitted={'logistic':LogisticRegression(max_iter=500),
        'forest':RandomForestClassifier(n_estimators=100,random_state=42)}
    metrics={'versions':dict(python=platform.python_version(),numpy=np.__version__,matplotlib=mpl.__version__,sklearn=sklearn.__version__),
             'class_order':d.target_names.tolist(),'train_counts':np.bincount(y[train]).tolist(),
             'val_counts':np.bincount(y[val]).tolist(), 'probe_A_cm':list(t.PROBE_A),'models':{}}
    metrics['protocol'] = dict(split_seed=42, train_size=len(train), validation_size=len(val),
        range_2d_cm=XY, map_grid=GRIDS_2D[-1], reference_midpoints=[480,360],
        three_dimensional_fit_size=int(np.sum(y>0)), near_tie_interval=[.4,.6],
        selected_view=t.CAMERA_VIEW, selected_3d_grid=t.PROBE_GRID,
        probability_rendering=dict(main='contourf', levels=t.PROB_LEVELS.tolist(),
                                   supplement='pcolormesh, nearest grid point'))
    xx,yy=grid_xy(*GRIDS_2D[-1]); guesses=[]
    fields = {}
    for name,m in fitted.items():
        m.fit(s.transform(X[train]),y[train]); valid_p=m.predict_proba(s.transform(X[val])); yp=m.classes_[valid_p.argmax(1)]; guesses.append(yp)
        labels,p=grid_eval(m,s,xx,yy)
        fields[name] = (labels, p)
        metrics['models'][name]=dict(correct=int(np.count_nonzero(y[val]==yp)),confusion=confusion_matrix(y[val],yp,labels=m.classes_).tolist(),
            probe_A=m.predict_proba(s.transform([t.PROBE_A]))[0].tolist(),
            errors=[dict(iris_index=int(i),features=X[i].tolist(),true=int(y[i]),pred=int(pred),p=pr.tolist()) for i,pred,pr in zip(val,yp,valid_p) if y[i]!=pred])
        fig,ax=plt.subplots(layout='constrained'); t.plot_regions(ax,xx,yy,labels,X,y); export(fig,out,name+'_regions')
        fig,axes=plt.subplots(1,3,layout='constrained'); t.plot_probabilities(axes,xx,yy,p,d.target_names[m.classes_]); export(fig,out,name+'_probabilities')
    metrics['val_predictions_differ']=int(np.sum(guesses[0]!=guesses[1]))
    mask=y>0; X3,y3=d.data[mask,1:4],y[mask]; m3=LogisticRegression(max_iter=1000).fit(X3,y3)
    for name, fn in [('boundary_3d',t.plot_boundary_3d),('probability_3d',t.plot_probability_3d)]:
        fig=plt.figure(); ax=fig.add_subplot(projection='3d'); fn(ax,m3,X3,y3); export(fig,out,name)
    report = out / 'report'
    orders = {key: model.classes_ for key, model in fitted.items()}
    export(panels.regions_by_model(xx, yy, fields, X, y), report, 'regions_by_model')
    export(panels.probabilities_by_model(xx, yy, fields, orders), report, 'probabilities_by_model')
    export(panels.spatial_pair(m3, X3, y3), report, 'spatial_pair')
    points=np.c_[[3.]*3,[5.]*3,[1.2,t.tie_width(m3),1.9]]
    vertices=np.column_stack([a.ravel() for a in t.boundary_vertices(m3,X3)]); np.testing.assert_allclose(m3.predict_proba(vertices)[:,1],.5,atol=1e-12)
    metrics['binary']=dict(weights=m3.coef_[0].tolist(),intercept=float(m3.intercept_[0]),
        bounds_cm=[X3.min(0).tolist(),X3.max(0).tolist()],width_slice=points[:,2].tolist(),
        slice_scores=m3.decision_function(points).tolist(),slice_q=m3.predict_proba(points)[:,1].tolist())
    extra=out/'comparisons'; metrics['sampling_2d']=sampling_2d(extra,fitted,s); metrics['sampling_3d']=[]
    metrics['probability_sampling_2d'] = probability_sampling(extra, fitted, s)
    for shape in GRIDS_3D:
        _,q=t.probe_values(m3,X3,shape)
        metrics['sampling_3d'].append(dict(grid=list(shape),total=len(q),near_tie=int(((q>=.4)&(q<=.6)).sum())))
    metrics['views_elev_azim']=[list(v) for v in VIEWS]; triples(extra,m3,X3,y3,True); triples(extra,m3,X3,y3,False)
    (out/'figure_data.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'outputs')
    run(parser.parse_args().out)
