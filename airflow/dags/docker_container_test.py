
from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="docker_container_test",
    description="Test Airflow execution inside an existing Docker container",
    start_date=datetime(2026, 12, 30),
    schedule=None,
    catchup=False,
    tags=["testing", "docker"],
)
def docker_container_test():

    @task
    def test_python_container():

        import docker

        client = docker.from_env()

        try:
            container = client.containers.get("egyptian-tts-python")

            result = container.exec_run(
                ["python", "--version"],
                demux=True,
            )

            stdout, stderr = result.output

            if stdout:
                print(stdout.decode().strip())

            if stderr:
                print(stderr.decode().strip())

            if result.exit_code != 0:
                raise RuntimeError(
                    f"Container command failed: {result.exit_code}"
                )

            print("Successfully executed a command inside the Python container!")

        finally:
            client.close()

    test_python_container()


docker_container_test()
