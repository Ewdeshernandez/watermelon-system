from core.field import updater as U


def test_update_check_uses_small_tag_list(monkeypatch):
    calls = []

    def fake(url, timeout, tries=2):
        calls.append(url)
        if "matching-refs" in url:
            return 200, [{"ref": "refs/tags/field-v0.11.9"}, {"ref": "refs/tags/field-v0.11.26"},
                         {"ref": "refs/tags/field-v0.11.27"}]
        if url.endswith("field-v0.11.27"):            # tag sin release publicado aún
            raise OSError("404")
        return 200, {"tag_name": url.rsplit("/", 1)[-1], "draft": False,
                     "assets": [{"name": "WatermelonRotordynamics-Setup.exe",
                                 "browser_download_url": "https://x/setup.exe"}]}
    monkeypatch.setattr(U, "_get_json", fake)
    info = U.check_for_update("0.11.25")
    assert info["version"] == "0.11.26" and info["setup_url"] == "https://x/setup.exe"
    assert U.check_for_update("0.11.26") is None
    assert not any("per_page=100" in c for c in calls)
