output_dir = "./outs/"
dirname = "./h5ad/"

dataset_covariate = "sample"

ncores = 16
omp_nthreads = 32
calc_hvg = True
exp_obj = True

from tqdm import tqdm
from multiprocessing import Pool
import pandas as pd
import pickle
import scanpy as sc
import os
import gc
import numpy as np
import binpacking
from collections import Counter
import scipy.sparse
import numpy as np
from functools import wraps
import time
from collections import defaultdict
import h5py
import glob
import gc
import math
from sklearn.decomposition import IncrementalPCA ## This is my own hacked version
from threadpoolctl import ThreadpoolController, threadpool_info
import gc
from pprint import pprint


import logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] - %(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(name=f"preprocess")
logger.info("Starting")

df = pd.read_csv(f"./metadata.csv", engine = "pyarrow")
thread_controller = ThreadpoolController()


def filter_dataframe(df):
    logger = logging.getLogger(name=f"filtering")
    plates = df[dataset_covariate].unique() ## This comes back in the order of appearance
    filter_mask = df["features"] < 500
    df["index"] = -1
    for _,_df in tqdm(df.groupby(dataset_covariate)):
        df.loc[_df.index, "index"] = list(range(len(_df)))    
    return df



df_meta = filter_dataframe(df)
big_datasets = dict(df_meta[dataset_covariate].value_counts())

# pickle.dump(df_meta, open("meta-filter.pickle","wb"))
    
del df
gc.collect()


def hvg(d, meta_df):
    logger = logging.getLogger(name=f"hvg-{d}")
    fpath = f"{dirname}/{d}.h5ad"
    failed = False
    hvg_out = f"{output_dir}/hvg/{d}.csv"
    use_cache = True
    try:
        if (os.path.isfile(hvg_out) and use_cache):
            logger.info(f"Skipping")
            return (failed, d)
        logger.info("Reading")
        ann = sc.read(fpath)
        total_cells = ann.n_obs
        logger.debug(f"Analyzing {ann.n_obs} out of {total_cells} cells")
        sc.pp.calculate_qc_metrics(ann, inplace = True)
        # target_sum = ann.obs.total_counts.median()
        target_sum = 10000
        logger.debug(f"Size factor {ann.n_obs} out of {total_cells} cells")
        MAT = sc.pp.normalize_total(ann, target_sum = target_sum, inplace = False)
        ann.layers["lognorm"] = sc.pp.log1p(MAT["X"])
        if ann.n_obs > 50:
            sc.pp.highly_variable_genes(ann, flavor="seurat", layer="lognorm", min_mean=0.001)
            logger.info(f"{ann.n_obs} cells, {ann.var.highly_variable.sum()} hvgs")
            ann.var[["highly_variable",  "means",  "dispersions",  "dispersions_norm"]].to_csv(hvg_out)
    except Exception as error:
        logger.info(f"Dataset error: {error}")
        failed = True
        # pass
    logger.debug(f"Finished")
    return (failed, d)


def hvg_genes_aggr(df_all):
    import numpy as np
    import scipy
    ## Collect some stats
    genes = df_all.feature_name.unique()
    ## N = len(df_all.dataset.unique())    
    hvg_df = df_all[df_all["highly_variable"]].copy()
    features_hvg = df_all.groupby("feature_name")["highly_variable"].sum()
    mean_dataset = len(genes) #df_meta.groupby("dataset_id")["n_measured_vars"].mean()
    tmp = hvg_df.groupby("dataset_id").size()# /len(genes)

    prob = []
    for d in tmp.index:
        prob.append(tmp.loc[d]/max(len(genes), mean_dataset))
    prob = np.array(prob)
    ## Approximate distribution as normal with mu, and sigma parameters
    ## whuber ftw
    ## https://stats.stackexchange.com/questions/9510/probability-distribution-for-different-probabilities
    mu = np.sum(prob) # mu
    sigma = np.sum(prob*(1-prob)) ## Sigma squared
    n = scipy.stats.norm.ppf(0.95, loc=mu, scale=np.sqrt(sigma)) 
    hvg_names = list(features_hvg[features_hvg > n].index)
    # hvgs = list(map(lambda x : x.replace("b","").replace("'",""), hvg_names))
    return n, hvg_names



if calc_hvg:

    logging.info(f"Datasets: {len(big_datasets)}")
    for d, _df in df_meta.groupby(dataset_covariate):
        hvg(d, _df)
        
    datasets = list(df_meta[dataset_covariate].unique())
    hvg_dict = dict()
    logging.info("Loading dataset hvg genes...")
    for d in tqdm(datasets):
        fpath =  f"./{output_dir}/hvg/{d}.csv"
        try:
            df = pd.read_csv(fpath, index_col=0)
            df["feature_name"] = df.index.astype(str)
            df["dataset_id"] = d
            hvg_dict[d] = df
        except:
            print(f"Dataset {d} does not have hvgs calculated")

    df_all = pd.concat(hvg_dict.values())
    n, hvgs = hvg_genes_aggr(df_all)
    logging.info(f"Highly variable genes identified in {len(hvg_dict)} datasets: {len(hvgs)} using {n} cutoff")

    with open(f"{output_dir}/hvgs.txt", 'w') as f:
        for item in hvgs:
            f.write(item+"\n")

def export_objects(d, meta_df):
    """Opens an object, keeps all soma_joinids of the dataset, filters
    hvg features, normalizes object and saves the object in a new
    location.
    """
    logger = logging.getLogger(name=f"export-{d}")
    fpath = f"{dirname}/{d}.h5ad"
    failed = False
    use_cache = True
    h5ad_out = f"{output_dir}/objects/{d}.h5ad"
    try:
        if (os.path.isfile(h5ad_out) and use_cache) or len(meta_df) == 0:
            logger.info(f"Skipping")
            return (failed, d)
        logger.info(f"Reading {len(meta_df)} cells")
        ann = sc.read(fpath)
        total_cells = ann.n_obs
        assert(total_cells == len(meta_df))
        # ann.obs["index"] = list(range(total_cells))
        # ann = ann[df["index"].values, :]
        sc.pp.calculate_qc_metrics(ann, inplace = True)
        # target_sum = ann.obs.total_counts.median()
        target_sum = 10000
        ann.obs = meta_df[["drug", "sample","BARCODE_SUB_LIB_ID", "plate"]]
        ann = ann[:, ann.var_names.isin(hvgs)].copy()
        MAT = sc.pp.normalize_total(ann, target_sum = target_sum, inplace = False)
        ann.X = sc.pp.log1p(MAT["X"])
        print(ann)
        ann.write_h5ad(h5ad_out)
        logger.info(f"Finished")
    except Exception as error:
        logging.info(f"Not processed with {error}")
        failed = True
        return (failed, d)
    


# export_objects("3faad104-2ab8-4434-816d-474d8d2641db", df_blood[df_blood["dataset_id"] == "3faad104-2ab8-4434-816d-474d8d2641db"]["soma_joinid"].values)
logging.info("Reading hvgs:")
with open(f"{output_dir}/hvgs.txt") as f:
    hvgs = list(map(lambda x : x.replace("\n", ""), f.readlines()))

if exp_obj:
    # for d in big_datasets.keys():
    for d,_df in df_meta.groupby(dataset_covariate):
        export_objects(d, _df)        


def initialize_datasets(dirname):
    datasets_index = defaultdict(dict)
    print("Initializing datasets")
    datasets = list(map(lambda x : x.replace(".h5ad", "").replace(dirname+"/", ""), glob.glob(f"{dirname}/*.h5ad")))
    for d in tqdm(datasets):
        f = h5py.File(f"{dirname}/{d}.h5ad")
        datasets_index[d]["fd"] = f
        datasets_index[d]["counter"] = 0
        indptr = f["X"]["indptr"][:]
        datasets_index[d]["indptr"] = indptr
        datasets_index[d]["cells"] = indptr.shape[0] - 1 ## only cell-indexed sorted
        datasets_index[d]["data"] = f["X"]["data"]
        datasets_index[d]["indices"] = f["X"]["indices"]
    return datasets_index

def get_cells_in_index(datasets_index):
    offset = 0
    for d in datasets_index.keys():
       datasets_index[d]["offset"] = offset
       offset += datasets_index[d]["cells"]
    return offset



def get_matrix(datasets_index, key_order, sample_dist, hvgs):
    offset = 0
    total_cells = 0
    ind = []
    dat = []
    indptr = [[0]]
    for _dindex, _cells in tqdm(sample_dist.items()):
        _key = key_order[_dindex]
        dataset = datasets_index[_key]
        _bounds = dataset["indptr"][dataset["counter"]:(dataset["counter"] + 1 + _cells)]
        ind.append(dataset["indices"][_bounds[0]:_bounds[-1]])
        dat.append(dataset["data"][_bounds[0]:_bounds[-1]])
        indptr.append(_bounds[1:] - _bounds[0] + offset)
        offset = indptr[-1][-1]    
        total_cells += _cells
        dataset["counter"] += _cells
    A = scipy.sparse.csc_matrix((np.concatenate(dat), np.concatenate(ind), np.concatenate(indptr)),
                                shape = (len(hvgs), total_cells))
    return A.T.toarray()


dirname = f"{output_dir}/objects"
datasets_index = initialize_datasets(dirname)
key_order = list(datasets_index.keys())
N = get_cells_in_index(datasets_index)
chunk_size = 1500000

ipca = IncrementalPCA(n_components = 50, batch_size = chunk_size)

blocks = math.ceil(N / chunk_size)

import random
import itertools
## Generate random sets

print(f"Shuffling {N} cells")
population = list(itertools.chain.from_iterable([list(itertools.repeat(k, datasets_index[key_order[k]]["cells"])) for k in range(len(key_order))]))
random.shuffle(population)






def timeit(func):
    logger = logging.getLogger(name=f"timing")
    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        logger.info(f'Function {func.__name__} took {total_time:.4f} seconds')
        return result
    return timeit_wrapper

@timeit
def fit(ipca, X, threads):
    logger = logging.getLogger(name="ipca")
    with thread_controller.limit(limits=threads):
        logger.info(f"Fitting matrix {X.shape} using {threads} threads")
        ipca.partial_fit(X)
    


for i in range(0, blocks):
    logging.info(f"Fetching data for {i+1}/{blocks} block")
    sample_dist = Counter(population[i*chunk_size:(i+1)*chunk_size])
    X = get_matrix(datasets_index, key_order,sample_dist, hvgs)
    fit(ipca, X, omp_nthreads)


logging.info("Saving ipca results")
with open(f"{output_dir}/streaming_pca.pickle", 'wb') as f:
        pickle.dump(ipca, f)

print("Projecting embeddings")

datasets_index = initialize_datasets(dirname)
key_order = list(datasets_index.keys())

N = get_cells_in_index(datasets_index)
chunk_size = 1500000
blocks = math.ceil(N/chunk_size)
print(f"Generate projections for {N} cells")
population = list(itertools.chain.from_iterable([list(itertools.repeat(k, datasets_index[key_order[k]]["cells"])) for k in range(len(key_order))]))

embeddings = []
for i in range(0, blocks):
    logging.info(f"Projecting block {i+1}/{blocks}")
    sample_dist = Counter(population[i*chunk_size:(i+1)*chunk_size])
    X = get_matrix(datasets_index, key_order, sample_dist, hvgs)
    embeddings.append(ipca.transform(X))
    print(f"Embedings {embeddings[-1].shape}")
    del X

logging.info("Saving embeddings")
with open(f"{output_dir}/embeddings.pickle", 'wb') as f:
        pickle.dump(embeddings, f)

# f = h5py.File(f"{output_dir}/pca-float.h5", "w")
# f.create_dataset("pca", data = embeddings, dtype="float32")
# f.close()

with open(f"{output_dir}/key_order.pickle", 'wb') as f:
        pickle.dump(key_order, f)


df_aligned = pd.concat([sc.read(dirname+"/"+d+".h5ad").obs for d in tqdm(key_order)])
with open(f"{output_dir}/aligned_meta.pickle", 'wb') as handle:
    pickle.dump(df_aligned, handle)

# f = h5py.File(f"{output_dir}/pca.h5", "w")
# f.create_dataset("pca", data = embeddings_all)
# f.close()


## Export metadata hack TODO maybe fix this so metadata is embedded on the h5ad files
max_pf = 3387
cols = ['drug', 'sample', 'BARCODE_SUB_LIB_ID',
        'cell_line_id', 'moa-fine', 'pubchem_cid', 'plate']

def read_metadata():
    dfs = []
    for i in tqdm(range(max_pf)):
        _df = pd.read_parquet(f"parquet/{i+1}.parquet", columns=cols)
        dfs.append(_df)
    return pd.concat(dfs)
df = read_metadata()

key_order = pickle.load(open("outs/key_order.pickle", "rb"))

dfs_dict = dict()
for k, _df in tqdm(df.groupby("sample"),total=len(key_order)):
    dfs_dict[k] = _df
dfs = pd.concat([dfs_dict[k] for k in key_order])

pickle.dump(dfs, "aligned_meta.pickle")
dfs.to_csv("outs/meta-aligned.csv")
 






