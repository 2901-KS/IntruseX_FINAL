# Active Behavioral Signature Schema

The active system is defined by the newly supplied dataset `data/raw/dataset_all.csv`, not by any older Ryu/controller schema.

The only accepted model vector is exactly 10-dimensional and ordered as:

`NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI`.

Older 14-feature definitions and their generator code are obsolete historical material. They must not be used to derive, rename, replace, or supplement the active features. The new CSV supplies the authoritative feature values for the current research pipeline.
