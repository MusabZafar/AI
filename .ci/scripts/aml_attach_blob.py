#!/usr/bin/env python3

import argparse
from pathlib import Path
import azureml.core
from azureml.core import Workspace, Datastore
from dotenv import find_dotenv
from AIHelpers.utilities import get_auth


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create an Azure ML workspace and register an Azure Blob datastore."
    )
    parser.add_argument(
        "-s", "--subscription_id", required=True, help="Azure subscription ID"
    )
    parser.add_argument(
        "--resource_group", required=True, help="Azure resource group name"
    )
    parser.add_argument(
        "--workspace_name", required=True, help="Azure ML workspace name"
    )
    parser.add_argument(
        "--workspace_region", required=True, help="Azure ML workspace region"
    )
    parser.add_argument(
        "--blob_datastore_name", required=True, help="Datastore name in Azure ML"
    )
    parser.add_argument(
        "--container_name", required=True, help="Azure Blob container name"
    )
    parser.add_argument(
        "--account_name", required=True, help="Azure Storage account name"
    )
    parser.add_argument(
        "--account_key", required=True, help="Azure Storage account key"
    )
    parser.add_argument(
        "--datastore_rg", required=True, help="Resource group of the storage account"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    env_path = find_dotenv()
    if env_path == "":
        Path(".env").touch()
        env_path = find_dotenv()

    ws = Workspace.create(
        name=args.workspace_name,
        subscription_id=args.subscription_id,
        resource_group=args.resource_group,
        location=args.workspace_region,
        create_resource_group=True,
        auth=get_auth(env_path),
        exist_ok=True,
    )
    Datastore.register_azure_blob_container(
        workspace=ws,
        datastore_name=args.blob_datastore_name,
        container_name=args.container_name,
        account_name=args.account_name,
        account_key=args.account_key,
        resource_group=args.datastore_rg,
    )


if __name__ == "__main__":
    print("AML SDK Version:", azureml.core.VERSION)
    main()
