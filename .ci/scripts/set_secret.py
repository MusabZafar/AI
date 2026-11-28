#!/usr/bin/python3

import argparse
from azure.keyvault import KeyVaultClient
from azure.common.client_factory import get_client_from_cli_profile
from dotenv import load_dotenv
import os

def set_secret(kv_endpoint, secret_name, secret_value):
    client = get_client_from_cli_profile(KeyVaultClient)

    client.set_secret(kv_endpoint, secret_name, secret_value)
    return "Successfully created secret: {secret_name} in keyvault: {kv_endpoint}".format(
        secret_name=secret_name, kv_endpoint=kv_endpoint)    

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('-n', '--secretName', required=True,
                        help="The name of the secret")
    parser.add_argument('--kvEndpoint',
                        default=os.getenv("KEYVAULT_ENDPOINT", "https://t3scriptkeyvault.vault.azure.net/"),
                        help="The Azure Key Vault endpoint URL")

    return parser.parse_args()


if __name__ == "__main__":

    load_dotenv(override=True)

    args = parse_args()
    key = os.getenv("storage_conn_string")
    if not key:
        raise ValueError("Environment variable 'storage_conn_string' is not set or is empty.")

    message = set_secret(args.kvEndpoint, args.secretName, key)

    print(message)
