"""Repository-wide SQA checks for syntax integrity, CI scripts, ARM templates, docs, and AI fixes."""

from __future__ import annotations

import ast
import base64
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_ROOT / "src"
REPO_ROOT = PACKAGE_ROOT.parents[1]
REAL_SENSOR_CSV = REPO_ROOT / "ai200-architectures" / "DeployMLModelPipelines" / "data" / "sensor_data.csv"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anomaly_detection.config import TrainingConfig  # noqa: E402
from anomaly_detection.model import ModelArtifact  # noqa: E402


def _load_module_with_mocks(script_path: Path, mock_modules: dict[str, types.ModuleType]):
    saved = {name: sys.modules.get(name) for name in mock_modules}
    sys.modules.update(mock_modules)
    try:
        spec = importlib.util.spec_from_file_location(f"sqa_{script_path.stem}", str(script_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


class TestRepositorySQA(unittest.TestCase):
    def test_all_python_files_in_repo_parse_cleanly(self) -> None:
        roots = [".ci", "ai100-samples", "ai200-architectures", "ai300-practices", "submodules", "utilities", "production"]
        skipped_dirs = {".git", "node_modules", "__pycache__", "third_party"}
        syntax_errors: list[tuple[str, int | None, str]] = []
        scanned = 0

        for root in roots:
            root_path = REPO_ROOT / root
            if not root_path.exists():
                continue
            for dp, dn, fn in os.walk(root_path):
                dn[:] = [d for d in dn if d not in skipped_dirs]
                for fname in fn:
                    if not fname.endswith(".py"):
                        continue
                    fpath = Path(dp) / fname
                    scanned += 1
                    try:
                        ast.parse(fpath.read_text(encoding="utf-8", errors="replace"), filename=str(fpath))
                    except SyntaxError as exc:
                        syntax_errors.append((str(fpath), exc.lineno, exc.msg))

        self.assertGreater(scanned, 700)
        self.assertEqual(syntax_errors, [], f"Syntax errors found: {syntax_errors}")

    def test_ci_scripts_mocked_execution_and_no_secret_leak(self) -> None:
        mock_ws_cls = mock.MagicMock()
        mock_ws_instance = mock.MagicMock()
        mock_ws_cls.create.return_value = mock_ws_instance
        mock_ds_cls = mock.MagicMock()
        mock_auth = mock.MagicMock(return_value="MOCK_AUTH")

        azureml_pkg = types.ModuleType("azureml")
        azureml_core = types.ModuleType("azureml.core")
        azureml_core.VERSION = "1.0.76"
        azureml_core.Workspace = mock_ws_cls
        azureml_core.Datastore = mock_ds_cls

        aihelpers_pkg = types.ModuleType("AIHelpers")
        aihelpers_utils = types.ModuleType("AIHelpers.utilities")
        aihelpers_utils.get_auth = mock_auth

        dotenv_mod = types.ModuleType("dotenv")
        dotenv_mod.find_dotenv = lambda: str(Path(tempfile.gettempdir()) / "sqa_dummy.env")
        dotenv_mod.load_dotenv = lambda override=True: None

        mocks = {
            "azureml": azureml_pkg,
            "azureml.core": azureml_core,
            "AIHelpers": aihelpers_pkg,
            "AIHelpers.utilities": aihelpers_utils,
            "dotenv": dotenv_mod,
        }

        aml_creation = _load_module_with_mocks(REPO_ROOT / ".ci" / "scripts" / "aml_creation.py", mocks)
        with mock.patch.object(
            sys,
            "argv",
            [
                "aml_creation.py",
                "--subscription_id", "sub-123",
                "--resource_group", "rg-test",
                "--workspace_name", "ws-test",
                "--workspace_region", "westus2",
            ],
        ):
            aml_creation.main()

        mock_ws_cls.create.assert_called_once_with(
            name="ws-test",
            subscription_id="sub-123",
            resource_group="rg-test",
            location="westus2",
            create_resource_group=True,
            auth="MOCK_AUTH",
            exist_ok=True,
        )

        mock_ws_cls.create.reset_mock()
        aml_attach = _load_module_with_mocks(REPO_ROOT / ".ci" / "scripts" / "aml_attach_blob.py", mocks)
        with mock.patch.object(
            sys,
            "argv",
            [
                "aml_attach_blob.py",
                "--subscription_id", "sub-123",
                "--resource_group", "rg-test",
                "--workspace_name", "ws-test",
                "--workspace_region", "eastus2",
                "--blob_datastore_name", "blobds",
                "--container_name", "datacontainer",
                "--account_name", "acctname",
                "--account_key", "acctsecretkey",
                "--datastore_rg", "ds-rg",
            ],
        ):
            aml_attach.main()

        mock_ws_cls.create.assert_called_once()
        mock_ds_cls.register_azure_blob_container.assert_called_once_with(
            workspace=mock_ws_instance,
            datastore_name="blobds",
            container_name="datacontainer",
            account_name="acctname",
            account_key="acctsecretkey",
            resource_group="ds-rg",
        )

        mock_kv_client = mock.MagicMock()
        azure_pkg = types.ModuleType("azure")
        azure_kv = types.ModuleType("azure.keyvault")
        azure_kv.KeyVaultClient = object
        azure_common = types.ModuleType("azure.common")
        azure_cf = types.ModuleType("azure.common.client_factory")
        azure_cf.get_client_from_cli_profile = lambda _cls: mock_kv_client

        kv_mocks = {
            "azure": azure_pkg,
            "azure.keyvault": azure_kv,
            "azure.common": azure_common,
            "azure.common.client_factory": azure_cf,
            "dotenv": dotenv_mod,
        }
        set_secret_mod = _load_module_with_mocks(REPO_ROOT / ".ci" / "scripts" / "set_secret.py", kv_mocks)
        secret_val = "SUPER_SECRET_STORAGE_CONN_STRING_XYZ"
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"storage_conn_string": secret_val}):
            with redirect_stdout(buf):
                msg = set_secret_mod.set_secret("https://vault.example/", "my-secret", os.getenv("storage_conn_string"))
                print(msg)
        self.assertNotIn(secret_val, buf.getvalue())
        mock_kv_client.set_secret.assert_called_once_with("https://vault.example/", "my-secret", secret_val)
        self.assertNotIn("print(key)", (REPO_ROOT / ".ci" / "scripts" / "set_secret.py").read_text(encoding="utf-8"))

    def test_ci_pipelines_arm_templates_schema_and_docs_integrity(self) -> None:
        arm_files = list((REPO_ROOT / "AzureDeployment").rglob("*.json"))
        self.assertEqual(len(arm_files), 4)
        for arm in arm_files:
            obj = json.loads(arm.read_text(encoding="utf-8"))
            self.assertIn("$schema", obj, f"Missing $schema in {arm}")
            self.assertIn("contentVersion", obj, f"Missing contentVersion in {arm}")
            self.assertIn("resources", obj, f"Missing resources in {arm}")

        cosmos = json.loads((REPO_ROOT / "AzureDeployment" / "CosmosDB" / "cosmosdb.json").read_text(encoding="utf-8"))
        self.assertEqual(
            [r["type"] for r in cosmos["resources"]],
            [
                "Microsoft.DocumentDB/databaseAccounts",
                "Microsoft.DocumentDB/databaseAccounts/sqlDatabases",
                "Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers",
            ],
        )
        acct_props = cosmos["resources"][0]["properties"]
        self.assertEqual(acct_props["consistencyPolicy"]["defaultConsistencyLevel"], "Session")
        self.assertTrue(acct_props["enableAutomaticFailover"])
        self.assertIn("backupPolicy", acct_props)
        self.assertIn("if(empty(parameters('keyVaultKeyUri'))", acct_props["keyVaultKeyUri"])

        aml = json.loads((REPO_ROOT / "AzureDeployment" / "AzureML" / "azureML.json").read_text(encoding="utf-8"))
        self.assertEqual(aml["parameters"]["publicNetworkAccess"]["defaultValue"], "Disabled")
        kv_res = [r for r in aml["resources"] if r["type"] == "Microsoft.KeyVault/vaults"][0]
        self.assertTrue(kv_res["properties"]["enablePurgeProtection"])
        st_res = [r for r in aml["resources"] if r["type"] == "Microsoft.Storage/storageAccounts"][0]
        self.assertFalse(st_res["properties"]["allowBlobPublicAccess"])
        self.assertEqual(st_res["properties"]["minimumTlsVersion"], "TLS1_2")

        schema = json.loads((REPO_ROOT / ".ci" / "listing_config_schema.json").read_text(encoding="utf-8"))
        self.assertNotIn("example.com", schema["$id"])
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn('"list"', json.dumps(schema))
        po = schema["properties"]["plan_overview"]
        self.assertEqual(po["type"], "array")
        self.assertNotIn("properties", po)
        self.assertFalse(po["items"]["additionalProperties"])
        self.assertEqual(
            po["items"]["properties"]["technical_configuration"]["properties"]["tenant_id"]["format"],
            "uuid",
        )
        self.assertEqual(
            schema["properties"]["offer_listing"]["properties"]["listing_uris"]["items"]["format"],
            "uri",
        )

        v5 = (REPO_ROOT / ".ci" / "stages" / "deploy_notebooks_stages_v5.yml").read_text(encoding="utf-8")
        self.assertNotIn("DefaultWorkingDirectory: ${{parameters.DeployLocation}}", v5)
        self.assertEqual(v5.count("DefaultWorkingDirectory: ${{parameters.DefaultWorkingDirectory}}"), 6)

        v2 = (REPO_ROOT / ".ci" / "stages" / "deploy_container_stages_v2.yml").read_text(encoding="utf-8")
        self.assertNotIn("DefaultWorkingDirectory: ${{parameters.DeployLocation}}", v2)
        self.assertIn("DefaultWorkingDirectory: ${{parameters.DefaultWorkingDirectory}}", v2)

        rel_stage = (REPO_ROOT / ".ci" / "stage" / "python_release_stage.yml").read_text(encoding="utf-8")
        self.assertIn("artifactFeed: $(repo)/$(release)", rel_stage)
        self.assertNotIn("--cov=cdm2ai", rel_stage)
        self.assertIn("--cov=$(module)", rel_stage)

        it_yml = (REPO_ROOT / ".ci" / "steps" / "azpapermill_iterator.yml").read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", it_yml)
        self.assertIn("${notebook%.ipynb}_output.ipynb", it_yml)

        short_yml = (REPO_ROOT / ".ci" / "steps" / "shorten_string.yml").read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", short_yml)
        self.assertNotIn("$Output_Variable=$(echo", short_yml)

        rts_yml = (REPO_ROOT / ".ci" / "python-ml-realtimeserving.yml").read_text(encoding="utf-8")
        self.assertIn('cron: "0 0 * * *"', rts_yml)

        env_yml = (REPO_ROOT / ".ci" / "environment.yml").read_text(encoding="utf-8")
        self.assertEqual(env_yml.count("nest_asyncio>=0.9.10"), 1)

        for doc_name in ("python_scoring.md", "python_training.md"):
            doc_path = REPO_ROOT / ".docs" / doc_name
            match = re.search(r'src="([^"]+)"', doc_path.read_text(encoding="utf-8"))
            self.assertIsNotNone(match)
            img_path = (doc_path.parent / match.group(1)).resolve()
            self.assertTrue(img_path.is_file())
            self.assertEqual(img_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_submodule_ai_hardening_and_predict_e2e(self) -> None:
        tex_src = (
            REPO_ROOT / "ai100-samples/seismic-deeplearning/contrib/experiments/interpretation/voxel2pixel/texture_net.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("nn.Conv3d(n_filters, n_classes, 1, 1),\n            nn.ReLU()", tex_src)
        self.assertIn("torch.argmax(logits, dim=1, keepdim=True)", tex_src)

        train_py = (
            REPO_ROOT / "ai100-samples/seismic-deeplearning/contrib/experiments/interpretation/voxel2pixel/train.py"
        ).read_text(encoding="utf-8")
        self.assertIn("optimizer.zero_grad(set_to_none=True)", train_py)
        self.assertIn("clip_grad_norm_", train_py)
        self.assertIn("CosineAnnealingLR", train_py)
        self.assertIn("with torch.no_grad():", train_py)
        self.assertIn("output.view(output.size(0), output.size(1))", train_py)
        self.assertNotIn("from torch.autograd import Variable", train_py)

        i3d_py = (REPO_ROOT / "ai300-practices/ComputerVision/contrib/action_recognition/i3d/test.py").read_text(encoding="utf-8")
        for marker in ("<<<<<<<", "=======", ">>>>>>>"):
            self.assertNotIn(marker, i3d_py)
        self.assertIn("weights_only=True", i3d_py)
        self.assertIn("torch.equal(rgb_targets, flow_targets)", i3d_py)

        predict_mod = _load_module_with_mocks(
            REPO_ROOT / "ai200-architectures/DeployMLModelPipelines/scripts/predict.py", {}
        )
        raw_df = pd.read_csv(REAL_SENSOR_CSV)
        dev1_sen1 = raw_df[(raw_df["Device"] == 1) & (raw_df["Sensor"] == 1)]["Value"].to_numpy(dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            data_dir = tmp_path / "data"
            preds_dir = tmp_path / "preds"
            models_dir.mkdir()
            data_dir.mkdir()

            ModelArtifact.fit_sensor(1, 1, dev1_sen1, config=TrainingConfig(nu=0.05, max_train_samples=250)).save(
                models_dir / "model_1_1.json"
            )
            sample_csv = data_dir / "sample.csv"
            pd.DataFrame(
                [
                    {"TS": "2026-01-01 00:00:00", "Device": 1, "Sensor": 1, "Value": 12.5},
                    {"TS": "2026-01-01 00:00:05", "Device": 1, "Sensor": 1, "Value": 99.0},
                ]
            ).to_csv(sample_csv, index=False)

            rc = predict_mod.main(["1", "1", str(models_dir), str(data_dir), "sample.csv", str(preds_dir)])
            self.assertEqual(rc, 0)
            out_files = list(preds_dir.glob("preds_1_1_*.csv"))
            self.assertEqual(len(out_files), 1)
            out_df = pd.read_csv(out_files[0])
            self.assertEqual(out_df["Prediction"].tolist(), [0, 1])

            out_empty = predict_mod.run_batch(1, 2, models_dir, data_dir, "sample.csv", preds_dir)
            self.assertTrue(pd.read_csv(out_empty).empty)

            nan_csv = data_dir / "nan.csv"
            pd.DataFrame(
                [{"TS": "2026-01-01 00:00:00", "Device": 1, "Sensor": 1, "Value": np.nan}]
            ).to_csv(nan_csv, index=False)
            with self.assertRaises(ValueError):
                predict_mod.run_batch(1, 1, models_dir, data_dir, "nan.csv", preds_dir)

    def test_pytorch_scoring_scripts_mocked_runtime(self) -> None:
        class _FakeTensor:
            def __init__(self, data) -> None:
                self.arr = np.asarray(data, dtype=np.float32)

            @property
            def ndim(self) -> int:
                return self.arr.ndim

            @property
            def shape(self):
                return self.arr.shape

            def size(self, dim: int) -> int:
                return self.arr.shape[dim]

            def numel(self) -> int:
                return int(self.arr.size)

            def unsqueeze(self, dim: int) -> "_FakeTensor":
                return _FakeTensor(np.expand_dims(self.arr, axis=dim))

            def to(self, _dev) -> "_FakeTensor":
                return self

            def detach(self) -> "_FakeTensor":
                return self

            def cpu(self) -> "_FakeTensor":
                return self

            def argmax(self, dim: int) -> "_FakeTensor":
                return _FakeTensor(np.argmax(self.arr, axis=dim))

            def reshape(self, *shape: int) -> "_FakeTensor":
                return _FakeTensor(self.arr.reshape(*shape))

            def item(self):
                return self.arr.item()

            def tolist(self):
                return self.arr.tolist()

            def __getitem__(self, item):
                return _FakeTensor(self.arr[item])

        class _NoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeModule:
            def eval(self):
                return self

            def to(self, _dev):
                return self

            def load_state_dict(self, _sd):
                return None

            def __call__(self, x):
                return self.forward(x)

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = np.float32
        fake_torch.device = lambda name: name
        fake_torch.no_grad = _NoGrad
        fake_torch.as_tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
        fake_torch.isfinite = lambda t: types.SimpleNamespace(all=lambda: bool(np.isfinite(t.arr).all()))
        fake_torch.softmax = lambda t, dim=1: _FakeTensor(
            np.exp(t.arr) / np.sum(np.exp(t.arr), axis=dim, keepdims=True)
        )
        fake_torch.max = lambda t, dim=1: (
            _FakeTensor(np.max(t.arr, axis=dim)),
            _FakeTensor(np.argmax(t.arr, axis=dim)),
        )

        class _FakePDMModel(_FakeModule):
            def forward(self, x: _FakeTensor):
                n = x.size(0)
                logits = np.tile(np.array([[0.1, 0.9]], dtype=np.float32), (n, 1))
                probas = np.tile(np.array([[0.85]], dtype=np.float32), (n, 1))
                return _FakeTensor(logits), _FakeTensor(probas)

        fake_torch.load = lambda path, map_location=None, weights_only=False: (
            _FakePDMModel() if "deep_pdm" in str(path) else {"weights": 1}
        )

        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = _FakeModule
        fake_nn.Sequential = lambda *args: (lambda x: x)
        fake_nn.Conv2d = lambda *args, **kwargs: None
        fake_nn.BatchNorm2d = lambda *args, **kwargs: None
        fake_nn.ReLU = lambda *args, **kwargs: None
        fake_nn.MaxPool2d = lambda *args, **kwargs: None
        fake_nn.Linear = lambda *args, **kwargs: None
        fake_torch.nn = fake_nn

        fake_tv = types.ModuleType("torchvision")
        fake_tv_tr = types.ModuleType("torchvision.transforms")
        fake_tv_tr.Compose = lambda ops: (lambda img: _FakeTensor(np.zeros((1, 28, 28), dtype=np.float32)))
        fake_tv_tr.ToTensor = lambda: None
        fake_tv_tr.Normalize = lambda *a: None
        fake_tv.transforms = fake_tv_tr

        fake_aml = types.ModuleType("azureml")
        fake_aml_core = types.ModuleType("azureml.core")
        fake_aml_model = types.ModuleType("azureml.core.model")
        fake_aml_model.Model = types.SimpleNamespace(get_model_path=lambda model_name: f"/models/{model_name}")

        fake_pil = types.ModuleType("PIL")
        fake_pil_img = types.ModuleType("PIL.Image")
        fake_pil_img.Image = object
        fake_pil_img.frombytes = lambda mode, size, data: ("img", mode, size, len(data))
        fake_pil_img.fromarray = lambda arr, mode="L": ("arr_img", arr.shape, mode)

        mocks = {
            "torch": fake_torch,
            "torch.nn": fake_nn,
            "torchvision": fake_tv,
            "torchvision.transforms": fake_tv_tr,
            "azureml": fake_aml,
            "azureml.core": fake_aml_core,
            "azureml.core.model": fake_aml_model,
            "PIL": fake_pil,
            "PIL.Image": fake_pil_img,
        }

        pdm_score = _load_module_with_mocks(
            REPO_ROOT / "ai300-practices/mlops/examples/deep_predictive_maintenance/score/score.py", mocks
        )
        pdm_score.init()
        single_out = pdm_score.run(json.dumps({"input_data": [[1.0, 2.0, 3.0]]}))
        self.assertEqual(single_out["prediction"], 1)
        self.assertAlmostEqual(single_out["likelihood"], 0.85, places=5)

        batch_out = pdm_score.run(json.dumps({"input_data": [[1.0, 2.0], [3.0, 4.0]]}))
        self.assertEqual(batch_out["predictions"], [1, 1])
        self.assertEqual(len(batch_out["likelihoods"]), 2)

        bad_out = pdm_score.run('{"input_data": [[NaN, 1.0]]}')
        self.assertIn("error", bad_out)
        self.assertNotIn("Traceback", json.dumps(bad_out))

        db_score = _load_module_with_mocks(
            REPO_ROOT / "ai300-practices/mlops/examples/MLOpsDatabricks/src/score/score.py", mocks
        )
        db_score.CNN.forward = lambda self, x: _FakeTensor(np.array([[0.0, 0.0, 5.0] + [0.0] * 7], dtype=np.float32))
        db_score.init()

        b64_bytes = base64.b64encode(b"\xff" * 98).decode("ascii")
        db_out = db_score.run(json.dumps({"image_base64": b64_bytes}))
        self.assertEqual(db_out["prediction"], "Pullover")
        self.assertGreater(db_out["confidence"], 0.9)

        latin1_str = bytes(range(128, 128 + 98)).decode("latin-1")
        db_legacy = db_score.run(json.dumps({"data": latin1_str}))
        self.assertEqual(db_legacy["prediction"], "Pullover")

        db_err = db_score.run(json.dumps({"pixels": [[1.0]]}))
        self.assertIn("error", db_err)
        self.assertNotIn("Traceback", json.dumps(db_err))


if __name__ == "__main__":
    unittest.main()
