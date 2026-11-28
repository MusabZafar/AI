#!/usr/bin/env python3

import argparse
from pathlib import Path
import azureml.core
from azureml.core import Workspace
from dotenv import find_dotenv
from AIHelpers.utilities import get_auth


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create or attach an Azure Machine Learning workspace."
    )
    parser.add_argument(
        "-s", "--subscription_id", required=True, help="Azure subscription ID"
    )
    parser.add_argument(
        "-rg", "--resource_group", required=True, help="Azure resource group name"
    )
    parser.add_argument(
        "-wn", "--workspace_name", required=True, help="Azure ML workspace name"
    )
    parser.add_argument(
        "-wr", "--workspace_region", required=True, help="Azure ML workspace region"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    env_path = find_dotenv()
    if env_path == "":
        Path(".env").touch()
        env_path = find_dotenv()

    Workspace.create(
        name=args.workspace_name,
        subscription_id=args.subscription_id,
        resource_group=args.resource_group,
        location=args.workspace_region,
        create_resource_group=True,
        auth=get_auth(env_path),
        exist_ok=True,
    )


if __name__ == "__main__":
    print("AML SDK Version:", azureml.core.VERSION)
    main()
