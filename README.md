This is repo is made for CS466.

First create the conda env using,

conda env create -f environment.yml





Experiment 1

First, generate the query json file and downlaod the structures.


python expt_gen_queries.py


python expt_1_download_afdb.py

Then, find the optimal match and mismatch scores.


python expt_1_optimize_scores.py

To visualize the separation, run, 


python expt_1_visualize_separation.py (The plot generated here is showm in the report).




Experiment 2


First download the entire proteome od E.coli from AFDB.


wget https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/UP000000625_83333_ECOLI_v6.tar

Then, generate the smith-waterman matrix using, 


python expt_2_gen_sw_matrix_unnormalized.py

Use the below command to generate a fasta file of all the sequences, which can be used to geenrate ESM embeddings.


python expt_2_gen_fasta.py


Use the below command to generate the esm embeddings. This code is taken from https://github.com/facebookresearch/esm. (Modify based on the model to be used)


python extract.py esm2_t30_150M_UR50D \
    ./proteins.fasta \
    ./esm_embeddings/150M/ \
    --include per_tok \
    --toks_per_batch 140000


Then, collect the go annotations for the proteins in structure dataset.


python expt_2_get_go.py


Finally, use this command to evaluate the performance of the smith-waterman embeddings. (Make sure to adjust the paths)


python expt_2_predit_go.py
