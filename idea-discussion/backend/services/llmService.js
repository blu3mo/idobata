import dotenv from "dotenv";
import OpenAI from "openai";

// dotenv is loaded in server.js, no need to load it again here.
dotenv.config({ override: true });

// --- Azure OpenAI configuration ---
const AZURE_OPENAI_API_KEY = process.env.AZURE_OPENAI_API_KEY;
const AZURE_OPENAI_ENDPOINT = process.env.AZURE_OPENAI_ENDPOINT; // e.g. https://my-resource.openai.azure.com
const AZURE_OPENAI_API_VERSION =
  process.env.AZURE_OPENAI_API_VERSION || "2024-05-01-preview";

// Deployment names you created in Azure for each target model
const AZURE_OPENAI_GPT41_DEPLOYMENT =
  process.env.AZURE_OPENAI_GPT41_DEPLOYMENT || "gpt-41";
const AZURE_OPENAI_O3_DEPLOYMENT =
  process.env.AZURE_OPENAI_O3_DEPLOYMENT || "o3";

function createAzureClientForDeployment(deploymentName) {
  if (!AZURE_OPENAI_API_KEY || !AZURE_OPENAI_ENDPOINT) {
    throw new Error(
      "Azure OpenAI is not configured. Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT."
    );
  }
  return new OpenAI({
    apiKey: AZURE_OPENAI_API_KEY,
    baseURL: `${AZURE_OPENAI_ENDPOINT}/openai/deployments/${deploymentName}`,
    defaultQuery: { "api-version": AZURE_OPENAI_API_VERSION },
    defaultHeaders: { "api-key": AZURE_OPENAI_API_KEY },
  });
}

// Instantiate clients for the two mapped targets
const azureClientGpt41 = createAzureClientForDeployment(
  AZURE_OPENAI_GPT41_DEPLOYMENT
);
const azureClientO3 = createAzureClientForDeployment(
  AZURE_OPENAI_O3_DEPLOYMENT
);
/**
 * Call an LLM model via OpenRouter API
 * @param {Array} messages - Array of message objects with role and content properties
 * @param {boolean} jsonOutput - Whether to request JSON output from the LLM
 * @param {string} model - Original model hint (gemini names will be mapped)
 * @returns {string|Object} - Returns parsed JSON object if jsonOutput=true, otherwise string content
 */
async function callLLM(
  messages,
  jsonOutput = false,
  model = "google/gemini-2.5-flash"
) {
  // Map incoming model hint to Azure deployment target
  const lower = String(model || "").toLowerCase();
  const target = lower.includes("gemini-2.5-pro") ? "o3" : "gpt41"; // default: flash -> gpt-4.1

  // Azure Chat Completions expects deployment via baseURL; do not send `model` in body
  const options = {
    messages: messages,
  };
  if (jsonOutput) {
    options.response_format = { type: "json_object" };
    // Ensure the last message prompts for JSON output explicitly
    if (messages.length > 0 && messages[messages.length - 1].role === "user") {
      messages[messages.length - 1].content +=
        "\n\nPlease respond ONLY in JSON format.";
    }
  }

  console.log(
    `Calling Azure OpenAI (${target}) with options:`,
    JSON.stringify(options, null, 2)
  );

  try {
    const client = target === "o3" ? azureClientO3 : azureClientGpt41;
    const completion = await client.chat.completions.create(options);
    console.log("LLM Response:", JSON.stringify(completion, null, 2)); // Log full response
    const content = completion.choices[0].message?.content;

    if (!content) {
      console.error("LLM returned empty content.");
      throw new Error("LLM returned empty content.");
    }

    if (jsonOutput) {
      try {
        let jsonString = content;

        // First attempt: Check for ```json ... ``` blocks
        const jsonMatch = content.match(/```json\s*([\s\S]*?)\s*```/);
        if (jsonMatch) {
          jsonString = jsonMatch[1];
          console.log("Found JSON in ```json``` block");
        } else {
          // Second attempt: Check for general ``` ... ``` blocks
          const codeBlockMatch = content.match(/```\s*([\s\S]*?)\s*```/);
          if (codeBlockMatch) {
            jsonString = codeBlockMatch[1];
            console.log("Found JSON in general ``` code block");
          }
        }

        // Try to parse the extracted or raw content
        return JSON.parse(jsonString);
      } catch (e) {
        console.error("Failed to parse LLM JSON response:", content, e);
        // Return the raw content if JSON parsing fails, maybe it's just text
        // Or throw a specific error if JSON is strictly required
        throw new Error(
          `LLM did not return valid JSON. Raw response: ${content}`
        );
      }
    }
    return content;
  } catch (error) {
    console.error("Error calling Azure OpenAI:", error);
    // Implement retry logic if needed
    throw error;
  }
}

// Simple test function
async function testLLM(model) {
  console.log("Testing LLM connection...");
  try {
    const response = await callLLM(
      [{ role: "user", content: "Hello!" }],
      false,
      model
    );
    console.log(`LLM Test Response (${model || "default model"}):`);
    console.log(response);
    return response;
  } catch (error) {
    console.error("LLM Test Failed:", error);
    throw error;
  }
}

// Mapped presets (incoming hints -> Azure targets)
const RECOMMENDED_MODELS = {
  "gemini-flash -> gpt-4.1": "google/gemini-2.5-flash",
  "gemini-pro -> o3": "google/gemini-2.5-pro",
};

export { callLLM, testLLM, RECOMMENDED_MODELS };
