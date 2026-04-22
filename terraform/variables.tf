variable "aws_region" {
  description = "AWS region for the project."
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project prefix used for resource names."
  type        = string
  default     = "mlops-log-anomaly"
}

variable "training_ec2_name" {
  description = "Name tag of the EC2 instance that runs training, inference, plots, and Streamlit."
  type        = string
}

variable "training_security_group_name" {
  description = "Name of the EC2 security group for the training instance."
  type        = string
}

variable "lambda_function_name" {
  description = "Stream processor Lambda function name."
  type        = string
}

variable "kinesis_stream_name" {
  description = "Kinesis Data Stream name."
  type        = string
}

variable "alarm_emails" {
  description = "Email addresses subscribed to CloudWatch alarm notifications."
  type        = list(string)
}

variable "custom_metric_namespace" {
  description = "CloudWatch custom metric namespace emitted by EC2 scripts."
  type        = string
  default     = "MLOpsProject"
}

variable "streamlit_allowed_cidr" {
  description = "CIDR allowed to access Streamlit dashboard on port 8501. Use your public IP /32 when possible."
  type        = string
  default     = "0.0.0.0/0"
}

variable "anomaly_alarm_threshold" {
  description = "Alarm threshold for anomalies detected per inference run."
  type        = number
  default     = 50
}

variable "drift_alarm_threshold" {
  description = "Alarm threshold for drift events detected per inference run."
  type        = number
  default     = 20
}
