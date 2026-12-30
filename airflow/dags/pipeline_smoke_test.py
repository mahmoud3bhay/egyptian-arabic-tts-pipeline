
from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="pipeline_smoke_test",
    description="Validate the Airflow installation and task execution",
    start_date=datetime(2026, 12, 30),
    schedule=None,
    catchup=False,
    tags=["testing"],
)
def pipeline_smoke_test():

    @task
    def verify_airflow():
        print("Airflow is working successfully!")
        print("The Egyptian Arabic TTS pipeline is ready for orchestration.")

    verify_airflow()


pipeline_smoke_test()
