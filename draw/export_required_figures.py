"""Rendering functions retained from the previous exporter. Maps come from Network.forward."""
import matplotlib as mpl
import numpy as np
from PIL import Image

def overlay(image,mask,color):
    out=image.copy()
    out[mask]=np.floor(.35*image[mask].astype('float32')+.65*np.asarray(color)).astype('uint8')
    return out


def heatmap(values,cmap='viridis',native=False):
    v=np.asarray(values,dtype='float32')
    assert np.isfinite(v).all()
    resized=np.asarray(Image.fromarray(v).resize((512,512),Image.Resampling.BILINEAR))
    lo,hi=(0.,1.) if native else tuple(float(x) for x in np.percentile(resized,[2,98]))
    if hi<=lo+1e-8: lo,hi=float(resized.min()),float(resized.max())
    if hi<=lo+1e-8: lo,hi=0.,1.
    unit=np.clip((resized-lo)/(hi-lo),0,1)
    image=(mpl.colormaps[cmap](unit)[...,:3]*255).round().astype('uint8')
    return image,{'colormap':cmap,'limits':[lo,hi],
                 'scale':'native probability' if native else '2nd-98th percentiles',
                 'resize':'bilinear 512x512; no crop'}


def save_png(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(image).save(path)




def export(folder, images, labels, logits, aux):
    prob = logits.sigmoid().cpu().numpy()
    save_png(folder/'query.png',images[0])
    save_png(folder/'query_gt.png',overlay(images[0],labels[0].numpy()==1,[75,0,130]))
    for i,im in enumerate(images[1:],1):
        save_png(folder/f'support_{i}.png', im)
        save_png(folder/f'support_gt_{i}.png',overlay(im,labels[i].numpy()==1,[75,0,130]))
    save_png(folder/'prediction.png',overlay(images[0],prob>=.5,[139,0,0]))
    save_png(folder/'decoder_probability.png',heatmap(prob,'plasma',True)[0])
    arrays = dict(decoder_probability=prob)
    if 'prior' in aux:
        prior = aux['prior'].cpu().numpy()
        arrays['query_prior'] = prior
        save_png(folder/'query_prior.png',heatmap(prior)[0])
        for branch in ['support','query']:
            for i,a in enumerate(aux[branch],1):
                name = f'{branch}_response_{i}'
                arrays[name] = a.amax(0).reshape(prior.shape).cpu().numpy()
                save_png(folder/(name+'.png'),heatmap(arrays[name])[0])
    np.savez_compressed(folder/'maps.npz',**arrays)
