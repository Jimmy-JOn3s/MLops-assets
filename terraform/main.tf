terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

data "aws_caller_identity" "current" {}

data "aws_instance" "training" {
  filter {
    name   = "tag:Name"
    values = [var.training_ec2_name]
  }

  filter {
    name   = "instance-state-name"
    values = ["pending", "running", "stopping", "stopped"]
  }
}

data "aws_security_group" "training" {
  name = var.training_security_group_name
}

resource "aws_sns_topic" "alarms" {
  name = "${var.project_name}-alarms"
}

resource "aws_sns_topic_subscription" "alarm_email" {
  for_each  = toset(var.alarm_emails)
  topic_arn = aws_sns_topic.alarms.arn
  protocol  = "email"
  endpoint  = each.value
}

resource "aws_security_group_rule" "streamlit_ingress" {
  type              = "ingress"
  security_group_id = data.aws_security_group.training.id
  from_port         = 8501
  to_port           = 8501
  protocol          = "tcp"
  cidr_blocks       = [var.streamlit_allowed_cidr]
  description       = "Streamlit ML dashboard access"
}

locals {
  alarm_actions             = [aws_sns_topic.alarms.arn]
  lambda_timeout_warning_ms = 120000
}

resource "aws_cloudwatch_metric_alarm" "lambda_errors" {
  alarm_name          = "${var.project_name}-lambda-errors"
  alarm_description   = "Stream processor Lambda has errors."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  statistic           = "Sum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    FunctionName = var.lambda_function_name
  }
}

resource "aws_cloudwatch_metric_alarm" "lambda_duration_high" {
  alarm_name          = "${var.project_name}-lambda-duration-high"
  alarm_description   = "Stream processor Lambda duration is high."
  namespace           = "AWS/Lambda"
  metric_name         = "Duration"
  statistic           = "Average"
  period              = 60
  evaluation_periods  = 2
  threshold           = local.lambda_timeout_warning_ms
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    FunctionName = var.lambda_function_name
  }
}

resource "aws_cloudwatch_metric_alarm" "lambda_throttles" {
  alarm_name          = "${var.project_name}-lambda-throttles"
  alarm_description   = "Stream processor Lambda is throttled."
  namespace           = "AWS/Lambda"
  metric_name         = "Throttles"
  statistic           = "Sum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    FunctionName = var.lambda_function_name
  }
}

resource "aws_cloudwatch_metric_alarm" "kinesis_write_throttle" {
  alarm_name          = "${var.project_name}-kinesis-write-throttle"
  alarm_description   = "Kinesis stream is rejecting writes due to provisioned throughput limits."
  namespace           = "AWS/Kinesis"
  metric_name         = "WriteProvisionedThroughputExceeded"
  statistic           = "Sum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    StreamName = var.kinesis_stream_name
  }
}

resource "aws_cloudwatch_metric_alarm" "kinesis_get_records_iterator_age" {
  alarm_name          = "${var.project_name}-kinesis-iterator-age-high"
  alarm_description   = "Kinesis consumer lag is high."
  namespace           = "AWS/Kinesis"
  metric_name         = "GetRecords.IteratorAgeMilliseconds"
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 2
  threshold           = 60000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    StreamName = var.kinesis_stream_name
  }
}

resource "aws_cloudwatch_metric_alarm" "ec2_cpu_high" {
  alarm_name          = "${var.project_name}-training-ec2-cpu-high"
  alarm_description   = "Training EC2 CPU is high."
  namespace           = "AWS/EC2"
  metric_name         = "CPUUtilization"
  statistic           = "Average"
  period              = 300
  evaluation_periods  = 2
  threshold           = 80
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    InstanceId = data.aws_instance.training.id
  }
}

resource "aws_cloudwatch_metric_alarm" "ec2_status_failed" {
  alarm_name          = "${var.project_name}-training-ec2-status-failed"
  alarm_description   = "Training EC2 status check failed."
  namespace           = "AWS/EC2"
  metric_name         = "StatusCheckFailed"
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 2
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions

  dimensions = {
    InstanceId = data.aws_instance.training.id
  }
}

resource "aws_cloudwatch_metric_alarm" "training_failed" {
  alarm_name          = "${var.project_name}-training-failed"
  alarm_description   = "EC2 model training failed."
  namespace           = var.custom_metric_namespace
  metric_name         = "TrainingRunFailed"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "no_inference_activity" {
  alarm_name          = "${var.project_name}-no-inference-activity"
  alarm_description   = "No successful inference run detected recently. Cron may have stopped."
  namespace           = var.custom_metric_namespace
  metric_name         = "InferenceRunSucceeded"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 3
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "anomalies_high" {
  alarm_name          = "${var.project_name}-anomalies-high"
  alarm_description   = "Anomaly count is high for an inference run."
  namespace           = var.custom_metric_namespace
  metric_name         = "AnomaliesDetected"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = var.anomaly_alarm_threshold
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "drift_high" {
  alarm_name          = "${var.project_name}-drift-high"
  alarm_description   = "Drift event count is high for an inference run."
  namespace           = var.custom_metric_namespace
  metric_name         = "DriftEventsDetected"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = var.drift_alarm_threshold
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_dashboard" "main" {
  dashboard_name = "MLOps-Log-Anomaly-Detection-Dashboard"

  dashboard_body = jsonencode({
    widgets = [
      {
        type   = "text"
        x      = 0
        y      = 0
        width  = 24
        height = 2
        properties = {
          markdown = "# MLOps Log Anomaly Detection Operations Dashboard\nCloudWatch monitors infrastructure and scheduled ML job health. EC2 Streamlit dashboard monitors ML plots, model comparison, anomaly records, and drift evidence."
        }
      },
      {
        type   = "metric"
        x      = 0
        y      = 2
        width  = 8
        height = 6
        properties = {
          title   = "Kinesis Stream Throughput"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          period  = 60
          metrics = [
            ["AWS/Kinesis", "IncomingRecords", "StreamName", var.kinesis_stream_name],
            [".", "IncomingBytes", ".", "."],
            [".", "PutRecords.SuccessfulRecords", ".", "."],
            [".", "PutRecords.FailedRecords", ".", "."],
            [".", "WriteProvisionedThroughputExceeded", ".", "."]
          ]
        }
      },
      {
        type   = "metric"
        x      = 8
        y      = 2
        width  = 8
        height = 6
        properties = {
          title   = "Stream Processor Lambda Health"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          period  = 60
          metrics = [
            ["AWS/Lambda", "Invocations", "FunctionName", var.lambda_function_name],
            [".", "Errors", ".", "."],
            [".", "Duration", ".", "."],
            [".", "Throttles", ".", "."]
          ]
        }
      },
      {
        type   = "metric"
        x      = 16
        y      = 2
        width  = 8
        height = 6
        properties = {
          title   = "Training EC2 Health"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          period  = 300
          metrics = [
            ["AWS/EC2", "CPUUtilization", "InstanceId", data.aws_instance.training.id],
            [".", "StatusCheckFailed", ".", "."]
          ]
        }
      },
      {
        type   = "metric"
        x      = 0
        y      = 8
        width  = 8
        height = 6
        properties = {
          title   = "EC2 Training Status"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          period  = 300
          metrics = [
            [var.custom_metric_namespace, "TrainingRunSucceeded"],
            [".", "TrainingRunFailed"],
            [".", "TrainingRows"],
            [".", "TrainingDurationSeconds"]
          ]
        }
      },
      {
        type   = "metric"
        x      = 8
        y      = 8
        width  = 8
        height = 6
        properties = {
          title   = "EC2 Inference Status"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          period  = 300
          metrics = [
            [var.custom_metric_namespace, "InferenceRunSucceeded"],
            [".", "InferenceFilesScored"],
            [".", "InferenceDurationSeconds"]
          ]
        }
      },
      {
        type   = "metric"
        x      = 16
        y      = 8
        width  = 8
        height = 6
        properties = {
          title   = "Anomalies and Drift"
          region  = var.aws_region
          view    = "timeSeries"
          stacked = false
          period  = 300
          metrics = [
            [var.custom_metric_namespace, "AnomaliesDetected"],
            [".", "DriftEventsDetected"]
          ]
        }
      }
    ]
  })
}
