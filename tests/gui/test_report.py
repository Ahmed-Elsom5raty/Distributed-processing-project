from gui import report
from gui.theme import LIGHT


def test_pdf_report_has_several_pages(tmp_path, make_fake_payload):
    from gui.history import ExperimentStore

    store = ExperimentStore(tmp_path / "results")
    samples = [
        make_fake_payload("kmeans", "sequential", n=1000, chunk=100),
        make_fake_payload("kmeans", "multicore", n=1000, chunk=100),
        make_fake_payload("kmeans", "distributed", n=1000, chunk=100),
        make_fake_payload("kmeans", "multicore", n=1000, chunk=500),
        make_fake_payload("graph", "sequential", n=1000, chunk=100),
        make_fake_payload("graph", "multicore", n=1000, chunk=100),
        make_fake_payload("graph", "distributed", n=1000, chunk=100),
    ]
    for payload in samples:
        store.add(payload)
    path = tmp_path / "report.pdf"
    report.build_report(path, store, store.all(), LIGHT)
    data = path.read_bytes()
    assert len(data) > 1000
    assert data.count(b"/Type /Page") >= 4
