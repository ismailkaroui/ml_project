import subprocess
from prefect import task, flow

IMAGE_NAME = "ismailsidibou/ismail_karoui_4ds5_mlops:latest"

@task
def build_docker_image():
    subprocess.run(["docker", "build", "-t", IMAGE_NAME, "."], check=True)

@task
def push_docker_image():
    subprocess.run(["docker", "push", IMAGE_NAME], check=True)

@task
def run_docker_container():
    subprocess.run(["docker", "rm", "-f", "mon_api_mlops"], check=False)
    subprocess.run([
        "docker", "run", "-d",
        "-p", "8000:8000",
        "--name", "mon_api_mlops",
        IMAGE_NAME
    ], check=True)

@flow(name="CD_Docker_Pipeline")
def cd_pipeline():
    build_docker_image()
    # push_docker_image()  # Désactivé pour finir en local sans attendre
    run_docker_container()

if __name__ == "__main__":
    cd_pipeline()
