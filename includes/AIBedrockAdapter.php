<?php

/**
 * @file
 * AWS Bedrock adapter for the AI module.
 *
 * This adapter implements AIProviderClient on the AWS Connect module (SigV4
 * signing and transport), translating shared chat-style method calls to AWS
 * Bedrock's Converse API. Until AWS Connect is enabled it falls back to the
 * bundled AWS SDK for PHP, which is deprecated and removed in the next major
 * release.
 *
 * Supports chat via the Converse API and embeddings via InvokeModel.
 * Models available through Bedrock include Anthropic Claude, Meta Llama,
 * Mistral, Amazon Titan, Cohere, and more.
 *
 * @see https://docs.aws.amazon.com/bedrock/latest/userguide/
 */
class AIBedrockAdapter extends AIAdapterBase {

  /** @var array Foundation model modality metadata, indexed by model ID. */
  protected $modelMetadata = [];

  /** @var array|null Catalog reused alongside foundation-model metadata. */
  protected $models;

  /**
   * AWS Access Key ID (mirrors $this->apiKey from base).
   *
   * @var string
   */
  protected $accessKeyId;

  /**
   * AWS Secret Access Key.
   *
   * @var string
   */
  protected $secretAccessKey;

  /**
   * AWS region.
   *
   * @var string
   */
  protected $region;

  /**
   * Generation request timeout in seconds; long Claude answers take minutes.
   */
  const GENERATION_TIMEOUT = 300;

  /**
   * The signed AWS client. Bedrock and Bedrock Runtime share one signing name.
   *
   * @var AwsConnectClient|null
   */
  protected $client = NULL;

  /**
   * The Bedrock Runtime SDK client (deprecated fallback).
   *
   * @var \Aws\BedrockRuntime\BedrockRuntimeClient|null
   */
  protected $runtimeClient = NULL;

  /**
   * The Bedrock SDK client for listing models (deprecated fallback).
   *
   * @var \Aws\Bedrock\BedrockClient|null
   */
  protected $bedrockClient = NULL;

  /**
   * Constructor.
   *
   * @param string         $api_key
   *   The AWS Access Key ID (resolved from the Key module).
   * @param AIApi|null $api
   *   Optional AIApi wrapper for logging.
   */
  public function __construct($api_key, ?AIApi $api = NULL) {
    parent::__construct($api_key, $api);
    $this->accessKeyId = $this->apiKey;

    if (empty($this->accessKeyId)) {
      throw new \Exception('AWS Access Key ID is required');
    }

    // Load the secret key from the providers config.
    $secret_key_name = ai_get_provider_setting('aws_bedrock', 'aws_secret_key', '');

    if (!empty($secret_key_name) && function_exists('key_get_key_value')) {
      $this->secretAccessKey = trim(key_get_key_value($secret_key_name));
    }

    if (empty($this->secretAccessKey)) {
      throw new \Exception(
        'AWS Secret Access Key is required. Configure it in the AI provider settings.'
      );
    }

    // Prefer the shared AI provider config and fall back to the legacy
    // module config so existing installs keep working after upgrade.
    $legacy_region = config_get('ai_provider_aws_bedrock.settings', 'aws_region');
    $this->region = ai_get_provider_setting('aws_bedrock', 'aws_region')
      ?: ($legacy_region ?: 'us-east-1');

    if (!$this->useAwsConnect()) {
      $this->loadAwsSdk();
    }
  }

  /**
   * Whether requests go through AWS Connect rather than the bundled SDK.
   */
  protected function useAwsConnect(): bool {
    return module_exists('aws_connect');
  }

  /**
   * {@inheritdoc}
   *
   * Bedrock requests are SigV4-signed by AwsConnectClient, not
   * backdrop_http_request. Return empty headers; the client handles auth.
   */
  protected function getDefaultHeaders(): array {
    return [];
  }

  /**
   * Load the AWS SDK autoloader.
   *
   * Prefers Composer Manager's global autoloader if available, then falls back
   * to the vendor directory bundled with this module.
   *
   * @deprecated Enable the AWS Connect module instead.
   */
  protected function loadAwsSdk() {
    if (class_exists('Aws\\Sdk')) {
      return;
    }

    if (module_exists('composer_manager') && function_exists('composer_manager_register_autoloader')) {
      composer_manager_register_autoloader();
      if (class_exists('Aws\\Sdk')) {
        return;
      }
    }

    $autoload = BACKDROP_ROOT . '/' . backdrop_get_path('module', 'ai_provider_aws_bedrock') . '/vendor/autoload.php';
    if (file_exists($autoload)) {
      require_once $autoload;
      return;
    }

    throw new \Exception(
      'AWS Bedrock needs the AWS Connect module. Add and enable AWS Connect; the bundled AWS SDK fallback is deprecated.'
    );
  }

  /**
   * Get the Bedrock Runtime client.
   *
   * @return \Aws\BedrockRuntime\BedrockRuntimeClient
   *   The runtime client for invoking models.
   */
  protected function getRuntimeClient() {
    if (!$this->runtimeClient) {
      $this->runtimeClient = new \Aws\BedrockRuntime\BedrockRuntimeClient([
        'version'     => 'latest',
        'region'      => $this->region,
        'credentials' => [
          'key'    => $this->accessKeyId,
          'secret' => $this->secretAccessKey,
        ],
      ]);
    }
    return $this->runtimeClient;
  }

  /**
   * Get the Bedrock client (for listing models).
   *
   * @return \Aws\Bedrock\BedrockClient
   *   The client for model management operations.
   */
  protected function getBedrockClient() {
    if (!$this->bedrockClient) {
      $this->bedrockClient = new \Aws\Bedrock\BedrockClient([
        'version'     => 'latest',
        'region'      => $this->region,
        'credentials' => [
          'key'    => $this->accessKeyId,
          'secret' => $this->secretAccessKey,
        ],
      ]);
    }
    return $this->bedrockClient;
  }

  /**
   * Get the signed AWS client.
   *
   * @return AwsConnectClient
   *   The client, signing as the "bedrock" service in the configured region.
   */
  protected function getClient(): AwsConnectClient {
    if (!$this->client) {
      $this->client = aws_connect_client('bedrock', $this->region,
        AwsConnectCredentialProvider::fromKeys($this->accessKeyId, $this->secretAccessKey));
    }
    return $this->client;
  }

  /**
   * Build a Bedrock control-plane URL (model and profile listings).
   */
  protected function controlUrl(string $path): string {
    return 'https://bedrock.' . $this->region . '.amazonaws.com' . $path;
  }

  /**
   * Build a Bedrock Runtime URL for a model operation.
   *
   * @param string $model_id
   *   The model or inference profile ID.
   * @param string $operation
   *   The operation: converse, converse-stream or invoke.
   */
  protected function runtimeUrl(string $model_id, string $operation): string {
    return 'https://bedrock-runtime.' . $this->region . '.amazonaws.com/model/'
      . rawurlencode($model_id) . '/' . $operation;
  }

  /**
   * Convert an SDK-shaped Converse payload to a REST request body.
   *
   * The model ID moves into the URL, and image bytes are base64-encoded as the
   * JSON protocol requires (the SDK did this for blob fields).
   *
   * @return array
   *   The model ID and the request body.
   */
  protected function converseRequest(array $payload): array {
    $model_id = $payload['modelId'];
    unset($payload['modelId']);
    foreach ($payload['messages'] ?? [] as $i => $message) {
      foreach ($message['content'] ?? [] as $j => $block) {
        if (isset($block['image']['source']['bytes'])) {
          $payload['messages'][$i]['content'][$j]['image']['source']['bytes'] = base64_encode($block['image']['source']['bytes']);
        }
      }
    }
    return [$model_id, $payload];
  }

  /**
   * List inference profiles (ListInferenceProfiles).
   */
  protected function listInferenceProfiles(): array {
    if ($this->useAwsConnect()) {
      return $this->getClient()->request('GET', $this->controlUrl('/inference-profiles'))->json();
    }
    return $this->getBedrockClient()->listInferenceProfiles([])->toArray();
  }

  /**
   * List foundation models (ListFoundationModels).
   */
  protected function listFoundationModels(): array {
    if ($this->useAwsConnect()) {
      return $this->getClient()->request('GET', $this->controlUrl('/foundation-models'))->json();
    }
    return $this->getBedrockClient()->listFoundationModels([])->toArray();
  }

  /**
   * Send one Converse request.
   *
   * @param array $payload
   *   The SDK-shaped Converse payload, including modelId.
   */
  protected function converseCall(array $payload): array {
    if ($this->useAwsConnect()) {
      [$model_id, $body] = $this->converseRequest($payload);
      return $this->getClient()->request('POST', $this->runtimeUrl($model_id, 'converse'), [
        'json' => $body,
        'timeout' => self::GENERATION_TIMEOUT,
      ])->json();
    }
    // The SDK validates toolChoice.any as an array, not a JSON object.
    if (isset($payload['toolConfig']['toolChoice']['any'])) {
      $payload['toolConfig']['toolChoice']['any'] = [];
    }
    return $this->getRuntimeClient()->converse($payload)->toArray();
  }

  /**
   * Send one ConverseStream request, passing each text delta to a callback.
   *
   * @param array $payload
   *   The SDK-shaped Converse payload, including modelId.
   * @param callable $on_text
   *   Called with each text delta.
   */
  protected function converseStreamCall(array $payload, callable $on_text): void {
    if ($this->useAwsConnect()) {
      [$model_id, $body] = $this->converseRequest($payload);
      $this->getClient()->requestEventStream('POST', $this->runtimeUrl($model_id, 'converse-stream'), [
        'json' => $body,
        'timeout' => self::GENERATION_TIMEOUT,
      ], function ($event_type, $event) use ($on_text) {
        if ($event_type === 'contentBlockDelta' && isset($event['delta']['text'])) {
          $on_text($event['delta']['text']);
        }
      });
      return;
    }
    foreach ($this->getRuntimeClient()->converseStream($payload)->get('stream') as $event) {
      if (isset($event['contentBlockDelta']['delta']['text'])) {
        $on_text($event['contentBlockDelta']['delta']['text']);
      }
    }
  }

  /**
   * Send one InvokeModel request with a JSON body and decode the response.
   */
  protected function invokeModelCall(string $model_id, array $payload): array {
    if ($this->useAwsConnect()) {
      return $this->getClient()->request('POST', $this->runtimeUrl($model_id, 'invoke'), [
        'json' => $payload,
        'headers' => ['Accept' => 'application/json'],
        'timeout' => self::GENERATION_TIMEOUT,
      ])->json();
    }
    $response = $this->getRuntimeClient()->invokeModel([
      'modelId'     => $model_id,
      'body'        => json_encode($payload),
      'contentType' => 'application/json',
    ]);
    return json_decode((string) $response['body'], TRUE) ?: [];
  }

  /**
   * {@inheritdoc}
   *
   * Builds the model list using a two-pass strategy:
   * 1. Fetch inference profiles for the configured region — these are the
   *    preferred model identifiers because many newer models *require* them.
   * 2. Fetch foundation models and add only those that are NOT already
   *    covered by an inference profile, filtering out models that are not
   *    usable for chat or embeddings (image generators, video, audio,
   *    rerank, etc.).
   */
  public function getModels(): array {
    if ($this->models !== NULL) {
      return $this->models;
    }
    try {
      $models = [];

      // Track which base model IDs are covered by inference profiles so we
      // can skip them when processing foundation models.
      $profile_base_ids = [];

      // ---- Pass 1: Inference profiles (preferred) ----
      // Only include profiles matching the configured region prefix or
      // 'global.' profiles.
      try {
        $region_prefix = $this->getRegionPrefix();
        $profiles_result = $this->listInferenceProfiles();
        if (!empty($profiles_result['inferenceProfileSummaries'])) {
          foreach ($profiles_result['inferenceProfileSummaries'] as $profile) {
            if (($profile['status'] ?? '') !== 'ACTIVE') {
              continue;
            }
            $id = $profile['inferenceProfileId'] ?? '';
            if (empty($id)) {
              continue;
            }

            // Filter by region prefix.
            if (preg_match('/^(us|eu|ap|global)\./', $id, $matches)) {
              $prefix = $matches[1] . '.';
              if ($prefix !== $region_prefix && $prefix !== 'global.') {
                continue;
              }
            }

            // Skip non-text profiles (image, video, audio models).
            if ($this->isNonTextModel($id)) {
              continue;
            }

            $name = !empty($profile['inferenceProfileName'])
              ? $profile['inferenceProfileName'] . ' (' . $id . ')'
              : $id;
            $models[$id] = $name;

            // Record the base model ID so we skip it in pass 2.
            $base_id = preg_replace('/^(us|eu|ap|global)\./', '', $id);
            $profile_base_ids[$base_id] = TRUE;
          }
        }
      }
      catch (\Exception $e) {
        watchdog(
          'ai_provider_aws_bedrock',
          'Could not fetch inference profiles: @error',
          ['@error' => $e->getMessage()],
          WATCHDOG_DEBUG
        );
      }

      // ---- Pass 2: Foundation models (fill gaps) ----
      $result = $this->listFoundationModels();
      if (!empty($result['modelSummaries'])) {
        foreach ($result['modelSummaries'] as $model) {
          if (!empty($model['modelId'])) {
            $this->modelMetadata[$model['modelId']] = $model;
          }
          // Skip non-active models.
          if (isset($model['modelLifecycle']['status'])
            && $model['modelLifecycle']['status'] !== 'ACTIVE'
          ) {
            continue;
          }

          $id = $model['modelId'];

          // Skip if an inference profile already covers this model.
          if (isset($profile_base_ids[$id])) {
            continue;
          }

          // Skip context-window / throughput variants (2+ colons).
          if (substr_count($id, ':') >= 2) {
            continue;
          }

          // Skip non-text models (image generators, video, audio, rerank).
          if ($this->isNonTextModel($id)) {
            continue;
          }

          $name = !empty($model['modelName'])
            ? $model['modelName'] . ' (' . $id . ')'
            : $id;
          $models[$id] = $name;
        }
      }

      if (!empty($models)) {
        asort($models);
        return $this->models = $models;
      }
    }
    catch (\Exception $e) {
      watchdog(
        'ai_provider_aws_bedrock',
        'Failed to fetch Bedrock models: @error',
        ['@error' => $e->getMessage()],
        WATCHDOG_ERROR
      );
    }

    // Return a curated fallback list if the API call fails.
    return $this->models = $this->getFallbackModels();
  }

  /**
   * Check if a model ID represents a non-text model.
   *
   * Filters out image generators, video models, audio/speech models, rerank
   * models, and other non-chat/non-embedding models that are not usable
   * through this adapter.
   *
   * @param string $model_id
   *   The model ID or inference profile ID.
   *
   * @return bool
   *   TRUE if the model should be excluded from the list.
   */
  protected function isNonTextModel(string $model_id): bool {
    // Strip region prefix for matching.
    $bare_id = preg_replace('/^(us|eu|ap|global)\./', '', $model_id);

    // Image generation models.
    if (preg_match('/\b(stable-|titan-image|nova-canvas|nova-reel)/i', $bare_id)) {
      return TRUE;
    }

    // Audio / speech models.
    if (preg_match('/\b(sonic|voxtral|pegasus|marengo)/i', $bare_id)) {
      return TRUE;
    }

    // Rerank models.
    if (strpos($bare_id, 'rerank') !== FALSE) {
      return TRUE;
    }

    // Safeguard / moderation-only models.
    if (strpos($bare_id, 'safeguard') !== FALSE) {
      return TRUE;
    }

    return FALSE;
  }

  /**
   * Get models by their capability.
   *
   * @param string $capability
   *   The capability to filter by (e.g., 'text', 'vision', 'embedding').
   *
   * @return array
   *   Array of model_id => label.
   */
  public function getModelsByCapability($capability): array {
    $models = $this->getModels();
    $filtered = [];
    $capability = ai_normalize_capability_name($capability);

    foreach ($models as $id => $label) {
      $is_match = FALSE;
      $base_id = preg_replace('/^(us|eu|ap|global)\./', '', $id);
      $metadata = $this->modelMetadata[$base_id] ?? [];
      $input = (array) ($metadata['inputModalities'] ?? []);
      $output = (array) ($metadata['outputModalities'] ?? []);

      switch ($capability) {
        case 'text':
          $is_match = $output ? in_array('TEXT', $output, TRUE) : strpos($id, 'embed') === FALSE && strpos($id, 'rerank') === FALSE;
          break;

        case 'embedding':
        case 'embeddings':
          $is_match = $output ? in_array('EMBEDDING', $output, TRUE) : strpos($id, 'embed') !== FALSE;
          break;

        case 'vision':
          if ($input && $output) {
            $is_match = in_array('IMAGE', $input, TRUE) && in_array('TEXT', $output, TRUE);
            break;
          }
          $is_match = (bool) preg_match(
            '/anthropic\.claude-3|anthropic\.claude-(?:sonnet|opus|haiku)-[4-9]|meta\.llama3.*vision|amazon\.nova-.*(pro|lite|sonic)|google\.gemma-3/i',
            $id
          );
          break;

        case 'tool_calling':
          $is_match = (bool) preg_match(
            '/anthropic\.claude-(?:3|(?:sonnet|opus|haiku)-[4-9])|amazon\.nova|meta\.llama3|mistral\.(?:large|small)/i',
            $id
          );
          break;

        case 'thinking':
          // thinking_budget is sent in Anthropic's format, so Claude only.
          $is_match = (bool) preg_match('/anthropic\.claude-(?:3-7|(?:sonnet|opus|haiku)-[4-9])/i', $id);
          break;

        case 'image':
        case 'moderation':
        case 'tts':
        default:
          $is_match = FALSE;
          break;
      }

      if ($is_match) {
        $filtered[$id] = $label;
      }
    }

    backdrop_alter('ai_model_capabilities', $filtered, $capability, $this);

    return $filtered;
  }

  /**
   * {@inheritdoc}
   */
  public function completions(
    string $model,
    string $prompt,
    $temperature,
    $max_tokens = 512,
    bool $stream_response = FALSE
  ) {
    // Route completions through the chat method using the Converse API.
    $messages = [
      ['role' => 'user', 'content' => $prompt],
    ];
    return $this->chat(
      $model,
      $messages,
      $temperature,
      $max_tokens,
      $stream_response
    );
  }

  /**
   * {@inheritdoc}
   */
  public function chat(
    string $model,
    array $messages,
    $temperature,
    $max_tokens = 1024,
    bool $stream_response = FALSE,
    array $context_extra = []
  ) {
    try {
      // Allow other modules to alter chat messages before sending.
      if (function_exists('backdrop_alter')) {
        $context = [
          'operation' => 'chat',
          'model'     => $model,
          'provider'  => 'aws_bedrock',
        ];
        if (empty($context_extra['skip_ai_message_alter'])) {
          backdrop_alter('ai_chat_messages', $messages, $context);
        }
      }

      $bedrock_messages = $this->convertMessages($messages);
      $system_messages = $this->extractSystemMessages($messages);

      $payload = [
        'modelId'         => $model,
        'messages'        => $bedrock_messages,
        'inferenceConfig' => [
          'maxTokens'   => (int) $max_tokens ?: 1024,
          'temperature' => max(0.0, min(1.0, (float) $temperature)),
        ],
      ];

      if (!empty($system_messages)) {
        $payload['system'] = $system_messages;
      }

      if (!empty($context_extra['thinking_budget'])) {
        $budget = max(1024, (int) $context_extra['thinking_budget']);
        $payload['additionalModelRequestFields']['thinking'] = [
          'type' => 'enabled',
          'budget_tokens' => $budget,
        ];
        // Claude rejects extended thinking unless temperature is 1 and
        // maxTokens leaves room for the answer beyond the budget.
        $payload['inferenceConfig']['temperature'] = 1.0;
        if ($payload['inferenceConfig']['maxTokens'] <= $budget) {
          $payload['inferenceConfig']['maxTokens'] = $budget + 1024;
        }
      }

      if ($stream_response) {
        return $this->handleStreamingResponse($model, $payload);
      }

      $response = $this->converse($model, $payload);

      // Extract text from the Converse API response.
      $text = '';
      if (isset($response['output']['message']['content'])) {
        foreach ($response['output']['message']['content'] as $block) {
          if (isset($block['text'])) {
            $text .= $block['text'];
          }
        }
      }

      return trim($text);
    }
    catch (\Exception $e) {
      watchdog(
        'ai_provider_aws_bedrock',
        'Chat error: @error',
        ['@error' => $e->getMessage()],
        WATCHDOG_ERROR
      );
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   */
  public function images(
    string $model,
    string $prompt,
    string $size,
    string $response_format,
    string $quality = 'standard',
    string $style = 'natural',
    ?string $output_format = NULL
  ) {
    // Bedrock supports image generation via Titan Image and Stable Diffusion,
    // but the shared AI interface is not well suited for these models.
    watchdog(
      'ai_provider_aws_bedrock',
      'Image generation via Bedrock is not yet supported through this adapter.',
      [],
      WATCHDOG_WARNING
    );
    throw new \RuntimeException('Image generation is not supported by the AWS Bedrock adapter.');
  }

  /**
   * {@inheritdoc}
   */
  public function textToSpeech(
    string $model,
    string $input,
    string $voice,
    string $response_format
  ) {
    watchdog(
      'ai_provider_aws_bedrock',
      'Text-to-speech is not supported by AWS Bedrock.',
      [],
      WATCHDOG_WARNING
    );
    throw new \RuntimeException('Text-to-speech is not supported by AWS Bedrock.');
  }

  /**
   * {@inheritdoc}
   */
  public function speechToText(
    string $model,
    string $file,
    string $task = 'transcribe',
    $temperature = 0.4,
    string $response_format = 'verbose_json'
  ) {
    watchdog(
      'ai_provider_aws_bedrock',
      'Speech-to-text is not supported by AWS Bedrock.',
      [],
      WATCHDOG_WARNING
    );
    throw new \RuntimeException('Speech-to-text is not supported by AWS Bedrock.');
  }

  /**
   * {@inheritdoc}
   */
  public function moderation(
    string $input,
    string $model = 'bedrock-moderation'
  ): array {
    watchdog(
      'ai_provider_aws_bedrock',
      'Moderation API is not directly supported by AWS Bedrock.',
      [],
      WATCHDOG_WARNING
    );
    throw new \RuntimeException('Moderation is not supported by AWS Bedrock.');
  }

  /**
   * {@inheritdoc}
   */
  public function embedding(
    string $input,
    string $model,
    bool $log = TRUE
  ): array {
    try {
      // Build the payload based on the model type.
      if (strpos($model, 'amazon.titan-embed') === 0) {
        $payload = ['inputText' => $input];
      }
      elseif (strpos($model, 'cohere.embed') === 0) {
        $payload = [
          'texts'      => [$input],
          'input_type' => 'search_document',
        ];
      }
      else {
        // Generic fallback.
        $payload = ['inputText' => $input];
      }

      try {
        $body = $this->invokeModelCall($model, $payload);
      }
      catch (\Exception $e) {
        // Retry with inference profile ID if on-demand isn't supported.
        $needs_profile = strpos($e->getMessage(), 'on-demand throughput isn\'t supported') !== FALSE;
        $lacks_prefix = !preg_match('/^(us|eu|ap)\./', $model);
        if ($needs_profile && $lacks_prefix) {
          $body = $this->invokeModelCall($this->resolveInferenceProfileId($model), $payload);
        }
        else {
          throw $e;
        }
      }


      // Extract embeddings based on model type.
      if (strpos($model, 'amazon.titan-embed') === 0) {
        return $body['embedding'] ?? [];
      }
      elseif (strpos($model, 'cohere.embed') === 0) {
        return $body['embeddings'][0] ?? [];
      }

      return $body['embedding'] ?? [];
    }
    catch (\Exception $e) {
      if ($log) {
        watchdog(
          'ai_provider_aws_bedrock',
          'Embedding error: @error',
          ['@error' => $e->getMessage()],
          WATCHDOG_ERROR
        );
      }
      throw $e;
    }
  }

  /**
   * {@inheritdoc}
   *
   * Converse takes sampling params under inferenceConfig. Newer Claude and
   * OpenAI models on Bedrock refuse temperature.
   */
  protected function optionalParams(): array {
    return ['inferenceConfig.temperature', 'inferenceConfig.topP'];
  }

  /**
   * Call Converse, dropping rejected params and resolving inference profiles.
   */
  protected function converse(string $model, array $payload): array {
    return $this->sendDroppingRejectedParams($model, $payload, function (array $payload) use ($model) {
      return $this->withInferenceProfileRetry($model, $payload, function (array $payload) {
        return $this->converseCall($payload);
      });
    });
  }

  /**
   * Retry with the region-prefixed inference profile when a model needs one.
   */
  protected function withInferenceProfileRetry(string $model, array $payload, callable $send) {
    try {
      return $send($payload);
    }
    catch (\Exception $e) {
      $needs_profile = strpos($e->getMessage(), 'on-demand throughput isn\'t supported') !== FALSE;
      $lacks_prefix = !preg_match('/^(us|eu|ap)\./', $model);
      if (!$needs_profile || !$lacks_prefix) {
        throw $e;
      }
      $profile_id = $this->resolveInferenceProfileId($model);
      watchdog(
        'ai_provider_aws_bedrock',
        'Model @model requires inference profile, retrying with @profile.',
        ['@model' => $model, '@profile' => $profile_id],
        WATCHDOG_INFO
      );
      $payload['modelId'] = $profile_id;
      return $send($payload);
    }
  }

  /**
   * Handle streaming responses via the Converse Stream API.
   *
   * @param string $model
   *   The requested model ID.
   * @param array $payload
   *   The Converse API payload.
   *
   * @return object
   *   A streaming response object. Its send() method makes the request and
   *   echoes text deltas as they arrive.
   */
  protected function handleStreamingResponse(string $model, array $payload) {
    // HTTP errors arrive before any event is read, so the same retries as
    // converse() apply to streaming.
    $stream = function () use ($model, $payload) {
      $this->sendDroppingRejectedParams($model, $payload, function (array $payload) use ($model) {
        return $this->withInferenceProfileRetry($model, $payload, function (array $payload) {
          $this->converseStreamCall($payload, function (string $text) {
            echo $text;
            @ob_flush();
            @flush();
          });
        });
      });
    };

    return new class($stream) {

      public function __construct(protected \Closure $stream) {}

      public function send() {
        try {
          ($this->stream)();
        }
        catch (\Exception $e) {
          watchdog(
            'ai_provider_aws_bedrock',
            'Streaming error: @error',
            ['@error' => $e->getMessage()],
            WATCHDOG_ERROR
          );
          throw $e;
        }
      }

    };
  }

  /**
   * Convert shared chat-style messages to Bedrock Converse API format.
   *
   * @param array $messages
   *   Array of messages in the shared chat format.
   *
   * @return array
   *   Converted messages for the Bedrock Converse API.
   */
  protected function convertMessages(array $messages): array {
    $bedrock_messages = [];

    foreach ($messages as $msg) {
      $role = $msg['role'] ?? 'user';

      // System messages are handled separately via the 'system' parameter.
      if ($role === 'system') {
        continue;
      }

      // OpenAI-shape tool results become toolResult blocks in a user turn.
      // Consecutive results merge into one turn: Converse requires roles to
      // alternate, and all results for one assistant turn belong together.
      if ($role === 'tool') {
        $result_text = $msg['content'] ?? '';
        if (!is_string($result_text)) {
          $result_text = json_encode($result_text);
        }
        // Converse rejects empty text blocks; use a sentinel for empty outputs.
        if ($result_text === '') {
          $result_text = '(no output)';
        }
        $block = [
          'toolResult' => [
            'toolUseId' => (string) ($msg['tool_call_id'] ?? ''),
            'content'   => [['text' => $result_text]],
          ],
        ];
        $last = count($bedrock_messages) - 1;
        if ($last >= 0
          && $bedrock_messages[$last]['role'] === 'user'
          && isset($bedrock_messages[$last]['content'][0]['toolResult'])) {
          $bedrock_messages[$last]['content'][] = $block;
        }
        else {
          $bedrock_messages[] = ['role' => 'user', 'content' => [$block]];
        }
        continue;
      }

      // Bedrock Converse API supports 'user' and 'assistant' roles.
      $bedrock_role = ($role === 'assistant') ? 'assistant' : 'user';

      $content = $msg['content'] ?? '';

      // OpenAI-shape assistant tool_calls become toolUse blocks. Without
      // this the calls were dropped and a text-less assistant turn became
      // an empty text block, which Converse rejects.
      if ($bedrock_role === 'assistant' && !empty($msg['tool_calls']) && is_array($msg['tool_calls'])) {
        $blocks = [];
        if (is_string($content)) {
          if (trim($content) !== '') {
            $blocks[] = ['text' => $content];
          }
        }
        elseif (is_array($content)) {
          foreach ($content as $block) {
            $converted = $this->convertContentBlock($block, $bedrock_role);
            if (isset($converted['text']) && $converted['text'] === '') {
              continue;
            }
            $blocks[] = $converted;
          }
        }
        foreach ($msg['tool_calls'] as $tc) {
          $args = $tc['function']['arguments'] ?? ($tc['arguments'] ?? []);
          if (is_string($args)) {
            // Decode without assoc flag so nested {} stay as stdClass objects;
            // json_decode($s, TRUE) would flatten {} to [] inside associative
            // arrays, breaking args like {"filters":{}}.
            $decoded = json_decode($args);
            if ($decoded === NULL && json_last_error() !== JSON_ERROR_NONE) {
              // Malformed model-generated JSON — surface as error state rather
              // than silently coercing to empty input, so callers can detect
              // and handle the failure.
              watchdog('ai_provider_aws_bedrock', 'Malformed tool argument JSON for "@tool": @error', [
                '@tool'  => $tc['function']['name'] ?? ($tc['name'] ?? ''),
                '@error' => json_last_error_msg(),
              ], WATCHDOG_WARNING);
              $args = ['_raw_args' => $args];
            }
            else {
              $args = $decoded;
            }
          }
          // 'input' must serialize as a JSON object. A stdClass from
          // json_decode passes through directly. An empty PHP array encodes
          // as [] and a sequential list as [...] — both rejected by Bedrock.
          if ($args instanceof \stdClass) {
            $input = $args;
          }
          elseif (is_array($args) && $args !== []) {
            $input = array_values($args) === $args ? (object) $args : $args;
          }
          else {
            $input = (object) [];
          }
          $blocks[] = [
            'toolUse' => [
              'toolUseId' => (string) ($tc['id'] ?? ''),
              'name'      => (string) ($tc['function']['name'] ?? ($tc['name'] ?? '')),
              'input'     => $input,
            ],
          ];
        }
        $bedrock_messages[] = ['role' => 'assistant', 'content' => $blocks];
        continue;
      }

      // Content can be a string or an array of content blocks. Converse
      // rejects empty content; skip empty turns.
      if (is_string($content)) {
        if (trim($content) === '') {
          continue;
        }
        $bedrock_messages[] = [
          'role'    => $bedrock_role,
          'content' => [
            ['text' => $content],
          ],
        ];
      }
      elseif (is_array($content)) {
        $blocks = [];
        foreach ($content as $block) {
          $converted = $this->convertContentBlock($block, $bedrock_role);
          if (isset($converted['text']) && $converted['text'] === '') {
            continue;
          }
          $blocks[] = $converted;
        }
        if ($blocks === []) {
          continue;
        }
        $bedrock_messages[] = [
          'role'    => $bedrock_role,
          'content' => $blocks,
        ];
      }
    }

    return $bedrock_messages;
  }

  /**
   * Convert a single shared chat content block into Bedrock format.
   *
   * @param mixed $block
   *   The incoming content block.
   * @param string $role
   *   The resolved Bedrock role for the parent message.
   *
   * @return array
   *   A Bedrock content block.
   */
  protected function convertContentBlock($block, string $role): array {
    if (is_string($block)) {
      return ['text' => $block];
    }

    if (!is_array($block)) {
      return ['text' => json_encode($block)];
    }

    $type = $block['type'] ?? NULL;

    if ($type === 'text') {
      return ['text' => $block['text'] ?? ''];
    }

    if ($type === 'image_url') {
      if ($role !== 'user') {
        throw new \Exception('AWS Bedrock only supports image inputs on user messages.');
      }

      return [
        'image' => $this->buildImageContentBlock($block['image_url'] ?? NULL),
      ];
    }

    return ['text' => json_encode($block)];
  }

  /**
   * Build a Bedrock image content block from a shared chat image reference.
   *
   * @param mixed $image_reference
   *   The image reference from the shared chat message.
   *
   * @return array
   *   A Bedrock image block.
   */
  protected function buildImageContentBlock($image_reference): array {
    $source = '';
    if (is_array($image_reference)) {
      $source = $image_reference['url'] ?? '';
    }
    elseif (is_string($image_reference)) {
      $source = $image_reference;
    }

    if ($source === '') {
      throw new \Exception('AWS Bedrock image input requires a valid image URL or data URI.');
    }

    $image = $this->loadImageBytes($source);

    return [
      'format' => $image['format'],
      'source' => [
        'bytes' => $image['bytes'],
      ],
    ];
  }

  /**
   * Load image bytes and format for Bedrock image inputs.
   *
   * Uses AIImageHelper::loadInputImage(), which accepts data URLs, this
   * site's files and public https URLs only, so a message cannot make the
   * server read local files or fetch internal addresses.
   *
   * @param string $source
   *   The image source.
   *
   * @return array
   *   Array with keys 'bytes' and 'format'.
   */
  protected function loadImageBytes(string $source): array {
    try {
      $image = AIImageHelper::loadInputImage($source);
    }
    catch (\InvalidArgumentException $e) {
      throw new \Exception('AWS Bedrock image input refused: ' . $e->getMessage());
    }

    return [
      'bytes' => $image['data'],
      'format' => $this->normalizeImageFormat(substr($image['mime'], strlen('image/'))),
    ];
  }

  /**
   * Normalize image extensions to Bedrock format names.
   *
   * @param string $format
   *   The detected image format.
   *
   * @return string
   *   A normalized image format for Bedrock.
   */
  protected function normalizeImageFormat(string $format): string {
    $format = strtolower(trim($format));
    $format = preg_replace('/\+xml$/', '', $format);

    if ($format === 'jpg') {
      $format = 'jpeg';
    }

    if (!in_array($format, ['png', 'jpeg', 'gif', 'webp'], TRUE)) {
      throw new \Exception('Unsupported image format for AWS Bedrock. Use PNG, JPEG, GIF, or WEBP.');
    }

    return $format;
  }

  /**
   * Extract system messages from the message array.
   *
   * @param array $messages
   *   Array of messages in the shared chat format.
   *
   * @return array
   *   System messages formatted for the Bedrock Converse API.
   */
  protected function extractSystemMessages(array $messages): array {
    $system = [];
    foreach ($messages as $msg) {
      if (isset($msg['role']) && $msg['role'] === 'system') {
        $text = is_string($msg['content'])
          ? $msg['content']
          : json_encode(
            $msg['content']
          );
        $text = trim($text);
        // Converse rejects empty text blocks.
        if ($text !== '') {
          $system[] = ['text' => $text];
        }
      }
    }
    return $system;
  }

  /**
   * Get the inference profile region prefix based on the configured region.
   *
   * AWS requires certain newer models to be invoked via inference profiles
   * rather than direct model IDs. The inference profile ID is the model ID
   * prefixed with a region group identifier (e.g., 'us.', 'eu.', 'ap.').
   *
   * @return string
   *   The region prefix (e.g., 'us.', 'eu.', 'ap.').
   */
  protected function getRegionPrefix(): string {
    if (strpos($this->region, 'us-') === 0 || strpos($this->region, 'ca-') === 0 || strpos($this->region, 'sa-') === 0) {
      return 'us.';
    }
    if (strpos($this->region, 'eu-') === 0) {
      return 'eu.';
    }
    if (strpos($this->region, 'ap-') === 0) {
      return 'ap.';
    }
    return 'us.';
  }

  /**
   * Resolve a model ID to an inference profile ID if needed.
   *
   * If the model ID already has a region prefix (e.g., 'us.anthropic...'),
   * it is returned as-is. Otherwise, the region prefix is prepended.
   *
   * @param string $model_id
   *   The original model ID.
   *
   * @return string
   *   The model ID with region prefix prepended.
   */
  protected function resolveInferenceProfileId(string $model_id): string {
    // Already has a region prefix.
    if (preg_match('/^(us|eu|ap)\./', $model_id)) {
      return $model_id;
    }
    return $this->getRegionPrefix() . $model_id;
  }

  /**
   * {@inheritdoc}
   */
  public function chatWithTools(string $model, array $messages, array $tools, $temperature, $max_tokens = 1024, string $tool_choice = 'auto', array $context_extra = []): array {
    try {
      $bedrock_messages = $this->convertMessages($messages);
      $system_messages = $this->extractSystemMessages($messages);

      $payload = [
        'modelId'         => $model,
        'messages'        => $bedrock_messages,
        'inferenceConfig' => [
          'maxTokens'   => (int) $max_tokens ?: 1024,
          'temperature' => max(0.0, min(1.0, (float) $temperature)),
        ],
      ];

      if (!empty($system_messages)) {
        $payload['system'] = $system_messages;
      }

      if (!empty($context_extra['thinking_budget'])) {
        $budget = max(1024, (int) $context_extra['thinking_budget']);
        $payload['additionalModelRequestFields']['thinking'] = [
          'type' => 'enabled',
          'budget_tokens' => $budget,
        ];
        // Claude rejects extended thinking unless temperature is 1 and
        // maxTokens leaves room for the answer beyond the budget.
        $payload['inferenceConfig']['temperature'] = 1.0;
        if ($payload['inferenceConfig']['maxTokens'] <= $budget) {
          $payload['inferenceConfig']['maxTokens'] = $budget + 1024;
        }
      }

      // Convert shared tools to Bedrock toolConfig.
      $bedrock_tools = [];
      foreach ($tools as $tool) {
        if (($tool['type'] ?? '') === 'function') {
          $bedrock_tools[] = [
            'toolSpec' => [
              'name'        => $tool['function']['name'],
              'description' => $tool['function']['description'] ?? '',
              'inputSchema' => [
                'json' => $tool['function']['parameters'] ?? (object) [],
              ],
            ],
          ];
        }
      }

      if (!empty($bedrock_tools)) {
        $payload['toolConfig'] = [
          'tools' => $bedrock_tools,
        ];
        if ($tool_choice === 'required') {
          $payload['toolConfig']['toolChoice'] = ['any' => (object) []];
        }
        elseif ($tool_choice !== 'auto' && $tool_choice !== 'none') {
          // If it's a specific function name.
          $payload['toolConfig']['toolChoice'] = ['tool' => ['name' => $tool_choice]];
        }
      }

      $response = $this->converse($model, $payload);

      $content = '';
      $tool_calls = [];
      if (isset($response['output']['message']['content'])) {
        foreach ($response['output']['message']['content'] as $block) {
          if (isset($block['text'])) {
            $content .= $block['text'];
          }
          if (isset($block['toolUse'])) {
            // Callers (ai_agents) require 'arguments' to be an array — a
            // JSON string fails their is_array() check and the tool runs
            // with no arguments.
            $input = $block['toolUse']['input'] ?? [];
            if (is_string($input)) {
              $decoded = json_decode($input, TRUE);
              if ($decoded === NULL && json_last_error() !== JSON_ERROR_NONE) {
                // Malformed JSON from Bedrock — preserve raw value as error
                // state rather than silently coercing to an empty array.
                watchdog('ai_provider_aws_bedrock', 'Malformed toolUse input JSON from Bedrock for "@tool": @error', [
                  '@tool'  => $block['toolUse']['name'] ?? '',
                  '@error' => json_last_error_msg(),
                ], WATCHDOG_WARNING);
                $input = ['_raw_input' => $input];
              }
              elseif (!is_array($decoded)) {
                // Valid JSON but a scalar — (array) casting would produce bogus
                // positional arguments, so treat it as an error state instead.
                watchdog('ai_provider_aws_bedrock', 'Unexpected scalar toolUse input from Bedrock for "@tool"', [
                  '@tool' => $block['toolUse']['name'] ?? '',
                ], WATCHDOG_WARNING);
                $input = ['_raw_input' => $input];
              }
              else {
                $input = $decoded;
              }
            }
            $tool_calls[] = [
              'id'        => $block['toolUse']['toolUseId'],
              'name'      => $block['toolUse']['name'],
              'arguments' => is_array($input) ? $input : (array) $input,
            ];
          }
        }
      }

      $stop_reason = $response['stopReason'] ?? 'stop';
      $finish_reason = 'stop';
      if ($stop_reason === 'tool_use') {
        $finish_reason = 'tool_calls';
      }
      elseif ($stop_reason === 'end_turn') {
        $finish_reason = 'stop';
      }
      elseif ($stop_reason === 'max_tokens') {
        $finish_reason = 'length';
      }

      return [
        'finish_reason' => $finish_reason,
        'content'       => trim($content),
        'tool_calls'    => $tool_calls,
        'raw'           => $response,
      ];
    }
    catch (\Exception $e) {
      watchdog('ai_provider_aws_bedrock', 'chatWithTools error: @error', ['@error' => $e->getMessage()], WATCHDOG_ERROR);
      throw $e;
    }
  }

  /**
   * Return a curated fallback list of popular Bedrock models.
   *
   * @return array
   *   Array of model_id => label.
   */
  protected function getFallbackModels(): array {
    return [
      'anthropic.claude-3-5-sonnet-20240620-v1:0' => 'Claude 3.5 Sonnet (anthropic.claude-3-5-sonnet-20240620-v1:0)',
      'anthropic.claude-3-haiku-20240307-v1:0'    => 'Claude 3 Haiku (anthropic.claude-3-haiku-20240307-v1:0)',
      'anthropic.claude-3-opus-20240229-v1:0'     => 'Claude 3 Opus (anthropic.claude-3-opus-20240229-v1:0)',
      'meta.llama3-8b-instruct-v1:0'              => 'Llama 3 8B Instruct (meta.llama3-8b-instruct-v1:0)',
      'meta.llama3-70b-instruct-v1:0'             => 'Llama 3 70B Instruct (meta.llama3-70b-instruct-v1:0)',
      'mistral.mistral-large-2402-v1:0'           => 'Mistral Large (mistral.mistral-large-2402-v1:0)',
      'mistral.mixtral-8x7b-instruct-v0:1'        => 'Mixtral 8x7B (mistral.mixtral-8x7b-instruct-v0:1)',
      'amazon.titan-text-express-v1'              => 'Titan Text Express (amazon.titan-text-express-v1)',
      'amazon.titan-embed-text-v1'                => 'Titan Embeddings G1 (amazon.titan-embed-text-v1)',
      'cohere.command-r-v1:0'                     => 'Command R (cohere.command-r-v1:0)',
    ];
  }

}
