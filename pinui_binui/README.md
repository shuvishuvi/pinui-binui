# Pinui Binui prediction

- **[tlv/](tlv/README.md)**: current work. Tel Aviv only, rich city data, predicts which residential
  buildings will enter urban renewal (plan or declaration) in the next 3 years.
- **[v1_multicity/](v1_multicity/README.md)**: first version, kept for reference. 20 cities,
  OpenStreetMap buildings + sale records, predicts Pinui Binui declarations.

Both share the raw data in `data/raw/` (not in git). Derived files: `data/tlv/`, `data/v1/`.
Setup: `pip install -r v1_multicity/requirements.txt` (same packages for both).
