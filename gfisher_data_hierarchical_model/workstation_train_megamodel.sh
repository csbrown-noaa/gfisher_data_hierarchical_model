WORKSTATION_NAME = megamodel_training
PROJECT = ggn-nmfs-osi-dev-1
REGION = us-central1
CLUSTER = workstation-cluster-1
CONFIG = nmfs-base-image-xlarge-gpu-base-image

gcloud workstations create $WORKSTATION_NAME \
  --project=$PROJECT \
  --region=$REGION \
  --cluster=$CLUSTER \
  --config=$CONFIG

gcloud workstations update $WORKSTATION_NAME \
  --project=$PROJECT \
  --region=$REGION \
  --cluster=$CLUSTER \
  --config=$CONFIG \
  --pd-disk-size=2048

gcloud workstations start $WORKSTATION_NAME \
  --project=$PROJECT \
  --region=$REGION \
  --cluster=$CLUSTER \
  --config=$CONFIG


