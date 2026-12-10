CORPUS ?= python3
RUST_DIR = rust/neuralese-scanner

.PHONY: check corpus hunt rust aegis clean

check: corpus hunt rust aegis
	@echo "=== tous les controles passent ==="

corpus:
	$(CORPUS) python/make_corpus.py

hunt:
	$(CORPUS) python/corpus_hunt.py

rust:
	cargo build --release --manifest-path $(RUST_DIR)/Cargo.toml
	cargo test --manifest-path $(RUST_DIR)/Cargo.toml
	$(RUST_DIR)/target/release/neuralese-scanner corpus/goldmine_dump.sql --min-run 24 --max-hits 12

aegis:
	$(CORPUS) python/aegis_bridge.py --profile eco

clean:
	rm -rf $(RUST_DIR)/target corpus/neuralese_goldmine.sqlite
