import scanpy as sc

d = sc.datasets.pbmc68k_reduced()
x = d.to_df()
x.insert(0, "label", d.obs.bulk_labels)
x.to_csv("data.csv", index_label="barcode")
